const API_BASE =
  import.meta.env.VITE_SPEECH_API_URL ?? 'http://127.0.0.1:8765';

export interface TranscribeResult {
  text: string;
  normalized: string;
  expected?: string;
  matched: boolean | null;
  similarity?: number | null;
  confidence?: number | null;
  score?: number | null;
  words: Array<{
    word?: string;
    text?: string;
    start?: number;
    end?: number;
    probability?: number;
  }>;
}

export async function checkSpeechBackend(): Promise<boolean> {
  try {
    const response = await fetch(`${API_BASE}/health`);
    return response.ok;
  } catch {
    return false;
  }
}

export class SpeechApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'SpeechApiError';
    this.status = status;
  }
}

async function extractErrorMessage(
  response: Response,
  fallback: string,
): Promise<string> {
  const raw = (await response.text()).trim();
  if (raw) {
    try {
      const parsed: unknown = JSON.parse(raw);
      if (
        typeof parsed === 'object' &&
        parsed !== null &&
        'detail' in parsed &&
        typeof (parsed as { detail: unknown }).detail === 'string'
      ) {
        const detail = (parsed as { detail: string }).detail.trim();
        if (detail) {
          return detail;
        }
      }
    } catch {
      // Response body is not JSON; fall back to raw text.
    }
    return raw;
  }
  return fallback;
}

export async function synthesizeGermanSpeech(
  text: string,
  options?: { voice?: string; speed?: number },
): Promise<Blob> {
  const response = await fetch(`${API_BASE}/api/tts`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text,
      lang: 'de',
      voice: options?.voice ?? 'F1',
      speed: options?.speed ?? 0.95,
    }),
  });

  if (!response.ok) {
    const message = await extractErrorMessage(
      response,
      `Errore TTS (${response.status})`,
    );
    throw new SpeechApiError(message, response.status);
  }

  return response.blob();
}

export async function transcribeGermanAudio(
  wavBlob: Blob,
  expected?: string,
): Promise<TranscribeResult> {
  const formData = new FormData();
  formData.append('file', wavBlob, 'recording.wav');
  formData.append('language', 'de');
  if (expected) {
    formData.append('expected', expected);
  }

  const response = await fetch(`${API_BASE}/api/transcribe`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const message = await extractErrorMessage(
      response,
      `Errore ASR (${response.status})`,
    );
    throw new SpeechApiError(message, response.status);
  }

  return (await response.json()) as TranscribeResult;
}
