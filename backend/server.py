import argparse
import difflib
import io
import os
import re
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any


def _is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path, prefix=".tedeskian-write-test-", delete=True
        ):
            pass
        return True
    except OSError:
        return False


def _configure_cache_dirs() -> Path:
    candidates: list[Path] = []
    xdg_env = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_env:
        candidates.append(Path(xdg_env).expanduser())

    if sys.platform == "darwin":
        candidates.append(Path.home() / "Library" / "Caches" / "com.tedeskian.desktop")
    else:
        candidates.append(Path.home() / ".cache")
        if sys.platform == "win32":
            local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
            if local_app_data:
                candidates.append(Path(local_app_data) / "com.tedeskian.desktop")

    fallback_dir = Path(tempfile.gettempdir()) / "tedeskian-cache"
    candidates.append(fallback_dir)

    cache_root = fallback_dir
    for candidate in candidates:
        if _is_writable_dir(candidate):
            cache_root = candidate
            break

    if not xdg_env or not _is_writable_dir(Path(xdg_env).expanduser()):
        os.environ["XDG_CACHE_HOME"] = str(cache_root)

    supertonic_env = os.environ.get("SUPERTONIC_CACHE_DIR", "").strip()
    supertonic_ok = False
    if supertonic_env:
        supertonic_path = Path(supertonic_env).expanduser()
        supertonic_ok = _is_writable_dir(supertonic_path.parent) and _is_writable_dir(
            supertonic_path
        )
    if not supertonic_ok:
        os.environ["SUPERTONIC_CACHE_DIR"] = str(cache_root / "supertonic3")

    hf_env = os.environ.get("HF_HOME", "").strip()
    if not hf_env or not _is_writable_dir(Path(hf_env).expanduser()):
        os.environ["HF_HOME"] = str(cache_root / "huggingface")

    os.environ.setdefault("CACTUS_TELEMETRY", "0")
    return cache_root


# Must run before importing ML libraries because huggingface_hub reads cache env vars at import time.
_configure_cache_dirs()

import cactus
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from supertonic import TTS


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)
    lang: str = Field(default="de")
    voice: str = Field(default="F1")
    speed: float = Field(default=1.0, ge=0.5, le=1.6)


_tts_lock = threading.RLock()
_asr_lock = threading.Lock()
_tts_engine: TTS | None = None
_voice_styles: dict[str, Any] = {}
_tts_cache: dict[tuple[str, str, str, float], bytes] = {}
_asr_warmed = False


def get_tts() -> TTS:
    global _tts_engine
    if _tts_engine is None:
        with _tts_lock:
            if _tts_engine is None:
                _tts_engine = TTS(model="supertonic-3", auto_download=True)
    return _tts_engine


def get_voice_style(tts: TTS, voice_name: str) -> Any:
    if voice_name not in _voice_styles:
        _voice_styles[voice_name] = tts.get_voice_style(voice_name=voice_name)
    return _voice_styles[voice_name]


def normalize_text(value: str) -> str:
    cleaned = re.sub(r"[^\w\säöüßÄÖÜ]", " ", value.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def compute_similarity(transcript: str, expected: str) -> float:
    norm_transcript = normalize_text(transcript)
    norm_expected = normalize_text(expected)
    if not norm_expected or not norm_transcript:
        return 0.0
    if norm_transcript == norm_expected:
        return 1.0
    best = difflib.SequenceMatcher(None, norm_transcript, norm_expected).ratio()
    for token in norm_transcript.split():
        ratio = difflib.SequenceMatcher(None, token, norm_expected).ratio()
        if ratio > best:
            best = ratio
    return round(best, 4)


def extract_confidence(words: list[dict[str, Any]], expected: str) -> float | None:
    if not words:
        return None
    norm_expected = normalize_text(expected)
    probs: list[float] = []
    matched_probs: list[float] = []
    for item in words:
        prob = item.get("probability")
        if not isinstance(prob, (int, float)):
            continue
        prob_f = max(0.0, min(1.0, float(prob)))
        probs.append(prob_f)
        token = normalize_text(str(item.get("word") or item.get("text") or ""))
        if norm_expected and token == norm_expected:
            matched_probs.append(prob_f)
    if matched_probs:
        return round(sum(matched_probs) / len(matched_probs), 4)
    if probs:
        return round(sum(probs) / len(probs), 4)
    return None


MIN_MATCH_CONFIDENCE = 0.85


def generate_phonetic_distractors(expected: str) -> list[str]:
    cleaned = expected.strip()
    if not cleaned:
        return []
    tokens = cleaned.split()
    if len(tokens) != 1:
        return [cleaned]

    word = tokens[0]
    vowels = "aeiouäöü"
    distractors = [word]

    last_vowel_idx = -1
    for idx in range(len(word) - 1, -1, -1):
        if word[idx].lower() in vowels:
            last_vowel_idx = idx
            break

    if last_vowel_idx >= 0:
        for replacement in ("a", "e", "i", "o", "u"):
            candidate = word[:last_vowel_idx] + replacement + word[last_vowel_idx + 1 :]
            if candidate.lower() != word.lower() and candidate not in distractors:
                distractors.append(candidate)

    if word.lower().startswith("h") and len(word) > 2:
        no_h = word[1:].capitalize() if word[0].isupper() else word[1:]
        if no_h not in distractors:
            distractors.append(no_h)

    return distractors


def matches_expected(transcript: str, expected: str) -> bool:
    norm_transcript = normalize_text(transcript)
    norm_expected = normalize_text(expected)
    if not norm_expected:
        return False
    if norm_transcript == norm_expected:
        return True
    tokens = norm_transcript.split()
    expected_tokens = norm_expected.split()
    if len(expected_tokens) == 1:
        return expected_tokens[0] in tokens
    return norm_expected in norm_transcript


def trim_silence(
    wav: np.ndarray,
    sample_rate: int,
    threshold: float = 0.001,
    pad_ms: int = 25,
) -> np.ndarray:
    if wav.size == 0:
        return wav
    non_silent = np.flatnonzero(np.abs(wav) > threshold)
    if non_silent.size == 0:
        return wav
    pad = int(sample_rate * pad_ms / 1000)
    start = max(0, int(non_silent[0]) - pad)
    end = min(wav.size, int(non_silent[-1]) + pad)
    return wav[start:end]


def _warmup_tts() -> None:
    try:
        with _tts_lock:
            tts = get_tts()
            get_voice_style(tts, "F1")
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_warmup_tts, daemon=True).start()
    yield


app = FastAPI(title="Tedeskian Speech API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:1420",
        "http://127.0.0.1:1420",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "tauri://localhost",
        "http://tauri.localhost",
        "https://tauri.localhost",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "tts_model": "Supertone/supertonic-3",
        "asr_model": "Cactus-Compute/whistle",
        "tts_loaded": _tts_engine is not None,
        "asr_warmed": _asr_warmed,
    }


@app.post("/api/tts")
def synthesize(req: TTSRequest) -> Response:
    cache_key = (req.text.strip(), req.lang, req.voice, round(req.speed, 2))
    cached = _tts_cache.get(cache_key)
    if cached is not None:
        return Response(content=cached, media_type="audio/wav")

    try:
        with _tts_lock:
            tts = get_tts()
            style = get_voice_style(tts, req.voice)
            wav, _duration = tts.synthesize(
                req.text.strip(),
                voice_style=style,
                lang=req.lang,
                speed=req.speed,
            )
            wav_1d = np.asarray(wav, dtype=np.float32).squeeze()
            wav_1d = trim_silence(wav_1d, tts.sample_rate)
            buffer = io.BytesIO()
            sf.write(buffer, wav_1d, tts.sample_rate, format="WAV", subtype="PCM_16")
            wav_bytes = buffer.getvalue()
            _tts_cache[cache_key] = wav_bytes
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS error: {exc}") from exc

    return Response(content=wav_bytes, media_type="audio/wav")


@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form(default="de"),
    expected: str = Form(default=""),
) -> dict[str, Any]:
    global _asr_warmed
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Audio file vuoto.")

    tmp_path = ""
    try:
        audio_data, sample_rate = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)

        if sample_rate != 16000 and len(audio_data) > 0:
            ratio = 16000 / sample_rate
            x_old = np.linspace(0.0, 1.0, len(audio_data))
            x_new = np.linspace(0.0, 1.0, max(1, int(len(audio_data) * ratio)))
            audio_data = np.interp(x_new, x_old, audio_data).astype(np.float32)

        fd, tmp_path = tempfile.mkstemp(suffix=".wav", prefix="whistle_")
        os.close(fd)
        sf.write(tmp_path, audio_data, 16000, subtype="PCM_16")

        distractors = generate_phonetic_distractors(expected) if expected else None

        with _asr_lock:
            result = cactus.transcribe(
                tmp_path,
                language=language or None,
                keywords=distractors or None,
                word_timestamps=True,
            )
            _asr_warmed = True

            text = str(result.get("text", "")).strip()
            words = result.get("words", []) or []
            matched = matches_expected(text, expected) if expected else None
            confidence = extract_confidence(words, expected)

            # Language-unbiased cross-check prevents German LM prior from snapping
            # mispronunciations (e.g. "Halla" -> "Hallo") into false positives.
            if matched is True and expected:
                unbiased = cactus.transcribe(
                    tmp_path,
                    language=None,
                    keywords=distractors or None,
                    word_timestamps=True,
                )
                unbiased_text = str(unbiased.get("text", "")).strip()
                unbiased_words = unbiased.get("words", []) or []
                if unbiased_text and not matches_expected(unbiased_text, expected):
                    text = unbiased_text
                    words = unbiased_words
                    confidence = extract_confidence(words, expected)
                    matched = False
                elif confidence is not None and confidence < MIN_MATCH_CONFIDENCE:
                    matched = False

        similarity = compute_similarity(text, expected) if expected else None
        if matched is True and confidence is not None:
            score = round((0.35 * (similarity or 1.0) + 0.65 * confidence) * 100)
        elif matched is False and similarity is not None and confidence is not None:
            score = round(min(similarity, confidence) * 100)
        elif similarity is not None:
            score = round(similarity * 100)
        else:
            score = None

        return {
            "text": text,
            "normalized": normalize_text(text),
            "expected": expected,
            "matched": matched,
            "similarity": similarity,
            "confidence": confidence,
            "score": score,
            "words": words,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ASR error: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def _watch_parent_stdin() -> None:
    try:
        while sys.stdin and sys.stdin.buffer.read(1024):
            pass
    except Exception:
        pass
    os._exit(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tedeskian local speech backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--watch-stdin",
        action="store_true",
        help="Exit automatically when parent closes stdin pipe",
    )
    args = parser.parse_args()

    # In PyInstaller --noconsole builds on Windows, stdout/stderr may be None,
    # which crashes uvicorn's default TTY log formatter.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    if args.watch_stdin:
        threading.Thread(target=_watch_parent_stdin, daemon=True).start()

    import uvicorn

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_config=None if getattr(sys, "frozen", False) else uvicorn.config.LOGGING_CONFIG,
    )


if __name__ == "__main__":
    main()
