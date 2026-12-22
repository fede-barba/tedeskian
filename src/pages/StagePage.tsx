import { useEffect, useRef, useState } from 'react';
import {
  ArrowLeft,
  CheckCircle2,
  Loader2,
  Mic,
  Play,
  RotateCcw,
  Square,
  Turtle,
  Volume2,
  AlertCircle,
  XCircle,
} from 'lucide-react';
import {
  AudioWaveform,
  type SyllableMarker,
} from '../components/AudioWaveform';
import {
  startWavRecording,
  type ActiveRecording,
} from '../lib/audioRecorder';
import {
  checkSpeechBackend,
  SpeechApiError,
  synthesizeGermanSpeech,
  transcribeGermanAudio,
  type TranscribeResult,
} from '../lib/speechApi';
import {
  analyzePronunciation,
  type PronunciationProfile,
} from '../lib/waveform';

export interface StagePageProps {
  title: string;
  completed: boolean;
  onComplete: () => void;
  onBack: () => void;
}

const TARGET_GERMAN = 'Hallo';
const TARGET_ITALIAN = 'Ciao';
const TARGET_IPA = '/ˈhalo/';
const TARGET_SYLLABLES = [
  { text: 'HA', stressed: true },
  { text: 'lo', stressed: false },
];
const TARGET_SYLLABLE_MARKERS: SyllableMarker[] = [
  { label: 'H (soffio)', start: 0.0, end: 0.2, isBreath: true },
  { label: 'HA', start: 0.2, end: 0.58, stressed: true },
  { label: 'lo', start: 0.58, end: 1.0 },
];
const TARGET_PRONUNCIATION_TIP =
  'H aspirata (come un soffio) · accento su HA';
const ANALYSIS_FRAME_COUNT = 96;

function getCharMatchStates(
  expected: string,
  spoken: string,
): Array<{ char: string; matched: boolean }> {
  const cleanSpoken = spoken
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]/gu, '');
  const expChars = [...expected];
  const expLower = expChars.map((c) => c.toLowerCase());
  const spkChars = [...cleanSpoken];

  const m = expLower.length;
  const n = spkChars.length;
  const dp: number[][] = Array.from({ length: m + 1 }, () =>
    Array<number>(n + 1).fill(0),
  );

  for (let i = m - 1; i >= 0; i -= 1) {
    for (let j = n - 1; j >= 0; j -= 1) {
      if (expLower[i] === spkChars[j]) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
  }

  const matched = new Array<boolean>(m).fill(false);
  let i = 0;
  let j = 0;
  while (i < m && j < n) {
    if (expLower[i] === spkChars[j]) {
      matched[i] = true;
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      i += 1;
    } else {
      j += 1;
    }
  }

  return expChars.map((char, idx) => ({
    char,
    matched: matched[idx],
  }));
}

export function StagePage({
  title,
  completed,
  onComplete,
  onBack,
}: StagePageProps) {
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [playingSpeed, setPlayingSpeed] = useState<'normal' | 'slow' | null>(
    null,
  );
  const [targetProfile, setTargetProfile] =
    useState<PronunciationProfile | null>(null);
  const [targetProgress, setTargetProgress] = useState<number | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const [liveAnalyser, setLiveAnalyser] = useState<AnalyserNode | null>(null);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [isReplayingUser, setIsReplayingUser] = useState(false);
  const [userProfile, setUserProfile] = useState<PronunciationProfile | null>(
    null,
  );
  const [userProgress, setUserProgress] = useState<number | null>(null);
  const [hasUserRecording, setHasUserRecording] = useState(false);
  const [result, setResult] = useState<TranscribeResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const isPlaying = playingSpeed !== null;

  const recordingRef = useRef<ActiveRecording | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const audioPromiseRef = useRef<Promise<HTMLAudioElement> | null>(null);
  const slowAudioRef = useRef<HTMLAudioElement | null>(null);
  const slowAudioUrlRef = useRef<string | null>(null);
  const slowAudioPromiseRef = useRef<Promise<HTMLAudioElement> | null>(null);
  const targetRafRef = useRef<number | null>(null);
  const userAudioRef = useRef<HTMLAudioElement | null>(null);
  const userAudioUrlRef = useRef<string | null>(null);
  const userProfileRef = useRef<PronunciationProfile | null>(null);
  const userRafRef = useRef<number | null>(null);

  const loadTargetAudio = (
    mode: 'normal' | 'slow' = 'normal',
  ): Promise<HTMLAudioElement> => {
    const isSlow = mode === 'slow';
    const currentRef = isSlow ? slowAudioRef : audioRef;
    const urlRef = isSlow ? slowAudioUrlRef : audioUrlRef;
    const promiseRef = isSlow ? slowAudioPromiseRef : audioPromiseRef;

    if (currentRef.current) {
      return Promise.resolve(currentRef.current);
    }
    if (promiseRef.current) {
      return promiseRef.current;
    }

    const promise = synthesizeGermanSpeech(`${TARGET_GERMAN}!`, {
      voice: 'F1',
      speed: isSlow ? 0.7 : 0.95,
    })
      .then((wavBlob) => {
        if (!isSlow) {
          void analyzePronunciation(wavBlob, ANALYSIS_FRAME_COUNT, {
            trimBounds: false,
          })
            .then((profile) => setTargetProfile(profile))
            .catch(() => {});
        }

        const url = URL.createObjectURL(wavBlob);
        if (urlRef.current) {
          URL.revokeObjectURL(urlRef.current);
        }
        urlRef.current = url;
        const audio = new Audio(url);
        audio.preload = 'auto';
        currentRef.current = audio;
        setBackendOnline(true);
        return audio;
      })
      .finally(() => {
        promiseRef.current = null;
      });

    promiseRef.current = promise;
    return promise;
  };

  const [backendRetryCount, setBackendRetryCount] = useState(0);

  useEffect(() => {
    let active = true;
    let timerId: number | null = null;
    const MAX_ATTEMPTS = 40;
    let attempts = 0;

    setBackendOnline(null);

    const pollBackend = async () => {
      if (!active) return;
      const ok = await checkSpeechBackend();
      if (!active) return;
      if (ok) {
        setBackendOnline(true);
        setError(null);
        void loadTargetAudio('normal').catch(() => {});
        return;
      }
      attempts += 1;
      if (attempts < MAX_ATTEMPTS) {
        timerId = window.setTimeout(() => {
          void pollBackend();
        }, 500);
      } else {
        setBackendOnline(false);
      }
    };

    void pollBackend();

    return () => {
      active = false;
      if (timerId !== null) {
        window.clearTimeout(timerId);
      }
      recordingRef.current?.cancel();
      if (targetRafRef.current !== null) {
        cancelAnimationFrame(targetRafRef.current);
      }
      if (userRafRef.current !== null) {
        cancelAnimationFrame(userRafRef.current);
      }
      audioRef.current?.pause();
      slowAudioRef.current?.pause();
      userAudioRef.current?.pause();
      if (audioUrlRef.current) {
        URL.revokeObjectURL(audioUrlRef.current);
        audioUrlRef.current = null;
      }
      if (slowAudioUrlRef.current) {
        URL.revokeObjectURL(slowAudioUrlRef.current);
        slowAudioUrlRef.current = null;
      }
      if (userAudioUrlRef.current) {
        URL.revokeObjectURL(userAudioUrlRef.current);
        userAudioUrlRef.current = null;
      }
      audioRef.current = null;
      slowAudioRef.current = null;
      userAudioRef.current = null;
    };
  }, [backendRetryCount]);

  const stopTargetRaf = () => {
    if (targetRafRef.current !== null) {
      cancelAnimationFrame(targetRafRef.current);
      targetRafRef.current = null;
    }
  };

  const stopUserRaf = () => {
    if (userRafRef.current !== null) {
      cancelAnimationFrame(userRafRef.current);
      userRafRef.current = null;
    }
  };

  const playTargetSpeech = async (mode: 'normal' | 'slow' = 'normal') => {
    setError(null);
    setPlayingSpeed(mode);
    try {
      audioRef.current?.pause();
      slowAudioRef.current?.pause();
      const audio = await loadTargetAudio(mode);
      stopTargetRaf();
      audio.pause();
      audio.currentTime = 0;
      setTargetProgress(0);

      const tick = () => {
        if (!audio.paused && audio.duration > 0) {
          setTargetProgress(Math.min(1, audio.currentTime / audio.duration));
          targetRafRef.current = requestAnimationFrame(tick);
        }
      };

      audio.onended = () => {
        stopTargetRaf();
        setTargetProgress(null);
        setPlayingSpeed(null);
      };
      audio.onerror = () => {
        stopTargetRaf();
        setTargetProgress(null);
        setPlayingSpeed(null);
        setError('Impossibile riprodurre audio.');
      };

      await audio.play();
      targetRafRef.current = requestAnimationFrame(tick);
    } catch (err) {
      stopTargetRaf();
      setTargetProgress(null);
      setPlayingSpeed(null);
      setBackendOnline(err instanceof SpeechApiError);
      setError(
        err instanceof Error
          ? err.message
          : 'Errore durante sintesi vocale Supertonic-3.',
      );
    }
  };

  const playUserRecording = async () => {
    if (!userAudioUrlRef.current) return;
    setIsReplayingUser(true);
    try {
      stopUserRaf();
      userAudioRef.current?.pause();
      const audio = new Audio(userAudioUrlRef.current);
      userAudioRef.current = audio;
      setUserProgress(0);

      const tick = () => {
        if (!audio.paused && audio.duration > 0) {
          const rawProgress = audio.currentTime / audio.duration;
          const activeProfile = userProfileRef.current;
          if (activeProfile) {
            const span = Math.max(
              0.05,
              activeProfile.speechEndRatio - activeProfile.speechStartRatio,
            );
            const mapped = Math.max(
              0,
              Math.min(
                1,
                (rawProgress - activeProfile.speechStartRatio) / span,
              ),
            );
            setUserProgress(mapped);
          } else {
            setUserProgress(Math.min(1, rawProgress));
          }
          userRafRef.current = requestAnimationFrame(tick);
        }
      };

      audio.onended = () => {
        stopUserRaf();
        setUserProgress(null);
        setIsReplayingUser(false);
      };
      audio.onerror = () => {
        stopUserRaf();
        setUserProgress(null);
        setIsReplayingUser(false);
      };

      await audio.play();
      userRafRef.current = requestAnimationFrame(tick);
    } catch {
      stopUserRaf();
      setUserProgress(null);
      setIsReplayingUser(false);
    }
  };

  const handleToggleRecording = async () => {
    setError(null);

    if (isRecording) {
      const activeRec = recordingRef.current;
      recordingRef.current = null;
      setIsRecording(false);
      setLiveAnalyser(null);
      if (!activeRec) return;

      setIsTranscribing(true);
      try {
        const wavBlob = await activeRec.stop();
        if (userAudioUrlRef.current) {
          URL.revokeObjectURL(userAudioUrlRef.current);
        }
        userAudioUrlRef.current = URL.createObjectURL(wavBlob);
        setHasUserRecording(true);
        void analyzePronunciation(wavBlob, ANALYSIS_FRAME_COUNT, {
          trimBounds: true,
        })
          .then((profile) => {
            userProfileRef.current = profile;
            setUserProfile(profile);
          })
          .catch(() => {
            userProfileRef.current = null;
            setUserProfile(null);
          });

        const response = await transcribeGermanAudio(wavBlob, TARGET_GERMAN);
        setBackendOnline(true);
        setResult(response);
        if (response.matched) {
          onComplete();
        }
      } catch (err) {
        setBackendOnline(err instanceof SpeechApiError);
        setError(
          err instanceof Error
            ? err.message
            : 'Errore durante riconoscimento vocale Whistle.',
        );
      } finally {
        setIsTranscribing(false);
      }
      return;
    }

    setResult(null);
    userProfileRef.current = null;
    setUserProfile(null);
    try {
      const rec = await startWavRecording();
      recordingRef.current = rec;
      setLiveAnalyser(rec.analyser);
      setIsRecording(true);
    } catch (err) {
      setError(
        err instanceof Error
          ? `Microfono non disponibile: ${err.message}`
          : 'Permesso microfono negato.',
      );
    }
  };

  const isSuccess = result?.matched === true;
  const matchScore =
    result?.score ??
    (result?.similarity != null ? Math.round(result.similarity * 100) : null);
  const charMatches = result
    ? getCharMatchStates(TARGET_GERMAN, result.normalized || result.text)
    : [];

  return (
    <div className="min-h-dvh w-full bg-[#121417] text-slate-100 flex flex-col">
      <header className="sticky top-0 z-20 flex shrink-0 items-center justify-between border-b border-zinc-800/80 bg-[#121417]/90 px-6 py-3.5 backdrop-blur-md">
        <button
          type="button"
          onClick={onBack}
          className="inline-flex items-center gap-2 rounded-lg border border-zinc-800 bg-zinc-900/80 px-3.5 py-2 text-sm font-medium text-zinc-200 transition-colors hover:border-zinc-700 hover:bg-zinc-800 active:scale-[0.98]"
        >
          <ArrowLeft className="h-4 w-4" />
          Indietro
        </button>

        <div className="flex items-center gap-2.5">
          <span className="text-xs font-medium text-zinc-500">{title}</span>
          <span
            className={`rounded-full border px-3 py-1 text-xs font-medium ${
              completed || isSuccess
                ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                : 'border-zinc-800 bg-zinc-900 text-zinc-400'
            }`}
          >
            {completed || isSuccess ? 'Completata' : 'Da fare'}
          </span>
        </div>
      </header>

      <section
        className={`animate-stage-content-in mx-auto flex w-full flex-1 flex-col items-center justify-center gap-5 px-6 py-6 transition-all duration-300 ${
          result ? 'max-w-5xl' : 'max-w-lg'
        }`}
      >
        {backendOnline === null && (
          <div className="flex w-full items-center justify-center gap-2.5 rounded-xl border border-white/10 bg-white/[0.03] px-4 py-2.5 text-xs text-neutral-300">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-emerald-400" />
            <span>Avvio del backend vocale in corso...</span>
          </div>
        )}

        {backendOnline === false && (
          <div className="flex w-full items-start justify-between gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-left text-xs text-amber-200">
            <div className="flex items-start gap-3">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
              <div>
                <p className="font-medium">Backend vocale non attivo</p>
                <p className="mt-0.5 text-amber-200/80">
                  {import.meta.env.DEV ? (
                    <>
                      Avvia il server locale con{' '}
                      <code className="rounded bg-black/30 px-1.5 py-0.5 text-amber-100">
                        pnpm speech
                      </code>{' '}
                      per usare Supertonic-3 e Whistle.
                    </>
                  ) : (
                    'Impossibile connettersi al servizio vocale locale. Riprova tra qualche secondo.'
                  )}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setBackendRetryCount((c) => c + 1)}
              className="shrink-0 rounded-lg border border-amber-400/30 bg-amber-400/15 px-2.5 py-1 text-[11px] font-medium text-amber-100 transition hover:bg-amber-400/25"
            >
              Riprova
            </button>
          </div>
        )}

        {error && (
          <div className="w-full rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-center text-xs text-rose-200">
            {error}
          </div>
        )}

        <div
          className={`grid w-full gap-6 ${
            result ? 'grid-cols-1 lg:grid-cols-2 lg:items-stretch' : 'grid-cols-1'
          }`}
        >
          {/* Left / primary column: Lesson prompt + Microphone */}
          <div className="flex flex-col justify-between gap-5">
            {/* Lesson prompt card */}
            <div className="w-full rounded-2xl border border-zinc-800/90 bg-[#181b20] p-6 text-center shadow-xl sm:p-7">
              <p className="text-xs font-medium uppercase tracking-widest text-zinc-400">
                Di&apos; &ldquo;{TARGET_ITALIAN}&rdquo; in tedesco
              </p>

              <h1 className="mt-2.5 text-5xl font-bold tracking-tight text-white">
                {TARGET_GERMAN}
              </h1>

              {/* Clear pronunciation breakdown */}
              <div className="mt-3.5 flex flex-col items-center gap-2">
                <div
                  className={`inline-flex items-center gap-3 rounded-xl border px-4 py-1.5 transition-all ${
                    isPlaying
                      ? 'border-emerald-400/50 bg-emerald-500/10 shadow-[0_0_20px_rgba(16,185,129,0.18)]'
                      : 'border-zinc-700/80 bg-zinc-900/80'
                  }`}
                >
                  <div className="inline-flex items-baseline gap-1 text-base tracking-wide">
                    {TARGET_SYLLABLES.map((syl, idx) => (
                      <span key={syl.text} className="inline-flex items-baseline">
                        {idx > 0 && (
                          <span className="mx-1 text-zinc-500">&middot;</span>
                        )}
                        <span
                          className={
                            syl.stressed
                              ? 'font-bold text-emerald-300 underline decoration-emerald-400/60 decoration-2 underline-offset-4'
                              : 'font-medium text-zinc-200'
                          }
                        >
                          {syl.text}
                        </span>
                      </span>
                    ))}
                  </div>
                  <span className="h-4 w-px bg-zinc-700" aria-hidden="true" />
                  <span className="font-mono text-sm font-medium text-zinc-200">
                    {TARGET_IPA}
                  </span>
                </div>
                <p className="text-xs text-zinc-400">{TARGET_PRONUNCIATION_TIP}</p>
              </div>

              {targetProfile && (
                <div className="mx-auto mt-4 w-full max-w-sm">
                  <AudioWaveform
                    profile={targetProfile}
                    syllables={TARGET_SYLLABLE_MARKERS}
                    progress={isPlaying ? targetProgress : null}
                    accent="emerald"
                    height={72}
                    label="Curva di intonazione target"
                    onClick={() => void playTargetSpeech('normal')}
                  />
                  <p className="mt-1.5 text-[11px] text-zinc-500">
                    Soffio (H) · Curva = intonazione
                  </p>
                </div>
              )}

              <div className="mt-4 flex items-center justify-center gap-2">
                <button
                  type="button"
                  onClick={() => void playTargetSpeech('normal')}
                  disabled={isPlaying}
                  className="inline-flex items-center gap-2 rounded-xl border border-zinc-700 bg-zinc-800 px-4 py-2 text-sm font-medium text-zinc-100 transition-colors hover:bg-zinc-700 active:scale-[0.98] disabled:opacity-60"
                >
                  {playingSpeed === 'normal' ? (
                    <Loader2 className="h-4 w-4 animate-spin text-emerald-400" />
                  ) : (
                    <Volume2 className="h-4 w-4 text-emerald-400" />
                  )}
                  Ascolta
                </button>
                <button
                  type="button"
                  onClick={() => void playTargetSpeech('slow')}
                  disabled={isPlaying}
                  aria-label="Ascolta lentamente a 0.7x"
                  className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700/90 bg-zinc-800/80 px-3 py-2 text-sm font-medium text-zinc-200 transition-colors hover:bg-zinc-700 active:scale-[0.98] disabled:opacity-60"
                >
                  {playingSpeed === 'slow' ? (
                    <Loader2 className="h-4 w-4 animate-spin text-sky-400" />
                  ) : (
                    <Turtle className="h-4 w-4 text-sky-400" />
                  )}
                  0.7x
                </button>
              </div>
            </div>

            {/* Microphone control */}
            {result ? (
              <div className="flex items-center gap-4 rounded-2xl border border-zinc-800/90 bg-[#181b20]/80 px-5 py-4 shadow-lg">
                <button
                  type="button"
                  onClick={() => void handleToggleRecording()}
                  disabled={isTranscribing}
                  aria-label={
                    isRecording ? 'Ferma registrazione' : 'Registra di nuovo'
                  }
                  className={`relative flex h-14 w-14 shrink-0 items-center justify-center rounded-full border-2 transition-all active:scale-95 disabled:opacity-60 ${
                    isRecording
                      ? 'border-rose-400 bg-rose-500/20 text-rose-300 shadow-[0_0_24px_rgba(244,63,94,0.35)]'
                      : 'border-zinc-700 bg-zinc-800/90 text-zinc-100 hover:border-zinc-500 hover:bg-zinc-800'
                  }`}
                >
                  {isRecording && (
                    <span className="absolute inset-0 animate-ping rounded-full bg-rose-500/25" />
                  )}
                  {isTranscribing ? (
                    <Loader2 className="h-5 w-5 animate-spin text-zinc-200" />
                  ) : isRecording ? (
                    <Square className="h-5 w-5 fill-current" />
                  ) : (
                    <Mic className="h-5 w-5" />
                  )}
                </button>

                <div className="min-w-0 flex-1 text-left">
                  <p className="text-sm font-medium text-zinc-200">
                    {isTranscribing
                      ? 'Controllo pronuncia con Whistle…'
                      : isRecording
                        ? 'Parla ora…'
                        : 'Vuoi riprovare?'}
                  </p>
                  <p className="mt-0.5 text-xs text-zinc-400">
                    {isTranscribing
                      ? 'Analisi audio in corso'
                      : isRecording
                        ? 'Premi di nuovo per fermare'
                        : `Premi il microfono e pronuncia "${TARGET_GERMAN}"`}
                  </p>
                </div>
              </div>
            ) : (
              <div className="flex flex-col items-center gap-3.5 pt-1">
                <button
                  type="button"
                  onClick={() => void handleToggleRecording()}
                  disabled={isTranscribing}
                  aria-label={
                    isRecording ? 'Ferma registrazione' : 'Inizia a parlare'
                  }
                  className={`relative flex h-20 w-20 items-center justify-center rounded-full border-2 transition-all active:scale-95 disabled:opacity-60 ${
                    isRecording
                      ? 'border-rose-400 bg-rose-500/20 text-rose-300 shadow-[0_0_32px_rgba(244,63,94,0.35)]'
                      : 'border-zinc-700 bg-zinc-800/90 text-zinc-100 hover:border-zinc-500 hover:bg-zinc-800'
                  }`}
                >
                  {isRecording && (
                    <span className="absolute inset-0 animate-ping rounded-full bg-rose-500/25" />
                  )}
                  {isTranscribing ? (
                    <Loader2 className="h-7 w-7 animate-spin text-zinc-200" />
                  ) : isRecording ? (
                    <Square className="h-6 w-6 fill-current" />
                  ) : (
                    <Mic className="h-7 w-7" />
                  )}
                </button>

                {isRecording && liveAnalyser && (
                  <div className="w-full max-w-sm">
                    <AudioWaveform
                      analyser={liveAnalyser}
                      accent="rose"
                      height={52}
                      label="Onda microfono live"
                    />
                  </div>
                )}

                <p className="text-sm text-zinc-400">
                  {isTranscribing
                    ? 'Controllo pronuncia con Whistle…'
                    : isRecording
                      ? 'Parla ora… premi di nuovo per fermare'
                      : `Premi il microfono e pronuncia "${TARGET_GERMAN}"`}
                </p>
              </div>
            )}
          </div>

          {/* Right column: Feedback card */}
          {result && (
            <div
              className={`animate-stage-content-in flex w-full flex-col justify-between rounded-2xl border p-6 shadow-xl transition-all ${
                isSuccess
                  ? 'border-emerald-500/35 bg-emerald-950/25'
                  : 'border-rose-500/30 bg-[#181b20]'
              }`}
            >
              <div>
                {/* Status & score header */}
                <div className="flex items-center justify-between gap-3">
                  <div
                    className={`inline-flex items-center gap-2 text-sm font-semibold ${
                      isSuccess ? 'text-emerald-300' : 'text-rose-300'
                    }`}
                  >
                    {isSuccess ? (
                      <CheckCircle2 className="h-4 w-4 shrink-0" />
                    ) : (
                      <XCircle className="h-4 w-4 shrink-0" />
                    )}
                    {isSuccess
                      ? 'Match pronuncia'
                      : 'Pronuncia non corrispondente'}
                  </div>

                  {matchScore !== null && (
                    <span
                      className={`rounded-full border px-2.5 py-0.5 font-mono text-xs font-semibold ${
                        isSuccess
                          ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-200'
                          : matchScore >= 60
                            ? 'border-amber-400/40 bg-amber-500/15 text-amber-200'
                            : 'border-rose-400/40 bg-rose-500/15 text-rose-200'
                      }`}
                    >
                      {matchScore}%
                    </span>
                  )}
                </div>

                {matchScore !== null && (
                  <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                    <div
                      style={{ width: `${Math.max(4, matchScore)}%` }}
                      className={`h-full rounded-full transition-all duration-300 ${
                        isSuccess
                          ? 'bg-emerald-400'
                          : matchScore >= 60
                            ? 'bg-amber-400'
                            : 'bg-rose-400'
                      }`}
                    />
                  </div>
                )}

                {/* What the user said vs expected */}
                <div className="mt-4 grid grid-cols-1 gap-3.5 rounded-xl border border-zinc-800/80 bg-[#14171c] p-4 text-left sm:grid-cols-2">
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                        Hai detto
                      </span>
                      {hasUserRecording && (
                        <button
                          type="button"
                          onClick={() => void playUserRecording()}
                          disabled={isReplayingUser}
                          className="inline-flex items-center gap-1 rounded-md border border-zinc-700/80 bg-zinc-800/80 px-2 py-0.5 text-[11px] font-medium text-zinc-200 transition-colors hover:bg-zinc-700 disabled:opacity-60"
                        >
                          <Play className="h-2.5 w-2.5 fill-current text-emerald-400" />
                          Riascolta
                        </button>
                      )}
                    </div>
                    <p className="mt-1.5 text-lg font-semibold text-white">
                      {result.text ? (
                        <>&ldquo;{result.text}&rdquo;</>
                      ) : (
                        <span className="text-sm font-normal text-zinc-500">
                          Nessuna parola rilevata
                        </span>
                      )}
                    </p>
                  </div>

                  <div className="border-t border-zinc-800/80 pt-3 sm:border-l sm:border-t-0 sm:pl-3.5 sm:pt-0">
                    <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                      Confronto con &ldquo;{TARGET_GERMAN}&rdquo;
                    </span>
                    <div className="mt-2 flex flex-wrap items-center gap-1">
                      {charMatches.map((item, idx) => (
                        <span
                          key={`${item.char}-${idx}`}
                          className={`inline-flex h-8 w-7 items-center justify-center rounded-md border font-mono text-base font-bold ${
                            item.matched
                              ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                              : 'border-rose-500/40 bg-rose-500/15 text-rose-300'
                          }`}
                        >
                          {item.char}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>

                {userProfile && (
                  <div className="mt-4">
                    <div className="mb-1.5 flex items-center justify-between gap-2 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                      <span>Confronto intonazione</span>
                      <span className="normal-case tracking-normal text-zinc-400">
                        Tratteggiata: modello · Piena: tu
                      </span>
                    </div>
                    <AudioWaveform
                      profile={userProfile}
                      referenceProfile={targetProfile}
                      syllables={TARGET_SYLLABLE_MARKERS}
                      progress={isReplayingUser ? userProgress : null}
                      accent={
                        isSuccess
                          ? 'emerald'
                          : matchScore !== null && matchScore >= 60
                            ? 'amber'
                            : 'rose'
                      }
                      height={84}
                      label="Confronto intonazione tra modello e tua pronuncia"
                      onClick={
                        hasUserRecording
                          ? () => void playUserRecording()
                          : undefined
                      }
                    />
                    {targetProfile?.hasInitialBreath &&
                      !userProfile.hasInitialBreath &&
                      !isSuccess && (
                        <p className="mt-2.5 rounded-lg border border-sky-500/25 bg-sky-500/10 px-3 py-2 text-left text-xs text-sky-200">
                          Suggerimento: prova a soffiare di più la H iniziale
                          prima della A.
                        </p>
                      )}
                  </div>
                )}
              </div>

              {/* Actions */}
              <div className="mt-5 flex items-center justify-end gap-2.5 border-t border-white/5 pt-4">
                {isSuccess ? (
                  <>
                    <button
                      type="button"
                      onClick={() => setResult(null)}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-800 px-4 py-2.5 text-sm font-medium text-zinc-200 transition-colors hover:bg-zinc-700 active:scale-[0.98]"
                    >
                      <RotateCcw className="h-4 w-4" />
                      Riprova
                    </button>
                    <button
                      type="button"
                      onClick={onBack}
                      className="rounded-xl bg-emerald-600 px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-emerald-500 active:scale-[0.98]"
                    >
                      Continua
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    onClick={() => setResult(null)}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-800 px-4 py-2 text-xs font-medium text-zinc-200 transition-colors hover:bg-zinc-700 active:scale-[0.98]"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    Riprova
                  </button>
                )}
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
