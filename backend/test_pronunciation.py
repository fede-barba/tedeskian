import asyncio
import io
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import UploadFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server


def synth_wav_16k(text: str, voice: str = "F1", speed: float = 0.95) -> bytes:
    tts = server.get_tts()
    style = server.get_voice_style(tts, voice)
    wav, _ = tts.synthesize(text, voice_style=style, lang="de", speed=speed)
    wav_1d = server.trim_silence(
        np.asarray(wav, dtype=np.float32).squeeze(), tts.sample_rate
    )
    ratio = 16000 / tts.sample_rate
    x_old = np.linspace(0.0, 1.0, len(wav_1d))
    x_new = np.linspace(0.0, 1.0, max(1, int(len(wav_1d) * ratio)))
    wav_16k = np.interp(x_new, x_old, wav_1d).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav_16k, 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


async def run_tests() -> int:
    cases = [
        # True positives (different voices and speeds)
        ("Hallo", "F1", 0.95, True),
        ("Hallo", "M1", 0.95, True),
        ("Hallo", "M1", 0.80, True),
        ("Hallo", "F2", 1.10, True),
        # Deliberate mispronunciations that must NOT match "Hallo"
        ("Halla", "F1", 0.95, False),
        ("Halla", "F1", 1.10, False),
        ("Halla", "M1", 1.00, False),
        ("Halli", "F1", 0.95, False),
        ("Alla", "F1", 0.95, False),
        ("Alo", "F1", 0.95, False),
    ]

    failures = 0
    for spoken, voice, speed, should_match in cases:
        wav_bytes = synth_wav_16k(spoken, voice=voice, speed=speed)
        upload = UploadFile(filename="rec.wav", file=io.BytesIO(wav_bytes))
        res = await server.transcribe(file=upload, language="de", expected="Hallo")
        ok = res["matched"] is should_match
        if not ok:
            failures += 1
        tag = "PASS" if ok else "FAIL"
        print(
            f"[{tag}] spoken={spoken:6s} ({voice} {speed:.2f}) "
            f"-> text={res['text']!r:10s} matched={str(res['matched']):5s} "
            f"conf={res['confidence']} score={res['score']}"
        )

    print(f"Summary: {len(cases) - failures}/{len(cases)} passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_tests()))
