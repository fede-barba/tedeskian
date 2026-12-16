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
    const message = await response.text();
    throw new Error(message || `Errore TTS (${response.status})`);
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
    const message = await response.text();
    throw new Error(message || `Errore ASR (${response.status})`);
  }

  return (await response.json()) as TranscribeResult;
}
