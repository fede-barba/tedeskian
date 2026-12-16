export interface AcousticFrame {
  /** Posizione normalizzata nel tempo [0..1] */
  t: number;
  /** Energia RMS normalizzata [0..1] */
  energy: number;
  /** Pitch relativo in semitoni rispetto alla mediana del parlante, normalizzato in [-1..1], oppure null se frame sordo/silenzio */
  pitchNorm: number | null;
  /** Intensità di aspirazione/suono sordo (es. H, s, ch) in [0..1] */
  breathiness: number;
  /** true se il frame è sonoro (vocale/consonante sonora con F0 affidabile) */
  voiced: boolean;
}

export interface PronunciationProfile {
  frames: AcousticFrame[];
  durationSec: number;
  /** Indice [0..1] dove inizia il parlato utile (per allineamento) */
  speechStartRatio: number;
  /** Indice [0..1] dove termina il parlato utile */
  speechEndRatio: number;
  /** true se è stata rilevata aspirazione iniziale significativa */
  hasInitialBreath: boolean;
}

export interface AnalyzePronunciationOptions {
  trimBounds?: boolean;
}

interface DecodedPcm {
  samples: Float32Array;
  sampleRate: number;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function extractPcm16MonoSamples(buffer: ArrayBuffer): DecodedPcm | null {
  if (buffer.byteLength < 44) return null;
  const view = new DataView(buffer);
  const riff =
    String.fromCharCode(
      view.getUint8(0),
      view.getUint8(1),
      view.getUint8(2),
      view.getUint8(3),
    ) === 'RIFF';
  const wave =
    String.fromCharCode(
      view.getUint8(8),
      view.getUint8(9),
      view.getUint8(10),
      view.getUint8(11),
    ) === 'WAVE';
  if (!riff || !wave) return null;

  let offset = 12;
  let audioFormat = 0;
  let numChannels = 1;
  let sampleRate = 0;
  let bitsPerSample = 16;
  let dataOffset = -1;
  let dataSize = 0;

  while (offset + 8 <= buffer.byteLength) {
    const id = String.fromCharCode(
      view.getUint8(offset),
      view.getUint8(offset + 1),
      view.getUint8(offset + 2),
      view.getUint8(offset + 3),
    );
    const size = view.getUint32(offset + 4, true);
    const chunkStart = offset + 8;

    if (id === 'fmt ' && chunkStart + 16 <= buffer.byteLength) {
      audioFormat = view.getUint16(chunkStart, true);
      numChannels = view.getUint16(chunkStart + 2, true);
      sampleRate = view.getUint32(chunkStart + 4, true);
      bitsPerSample = view.getUint16(chunkStart + 14, true);
    } else if (id === 'data') {
      dataOffset = chunkStart;
      dataSize = Math.min(size, buffer.byteLength - chunkStart);
      break;
    }
    offset = chunkStart + size + (size % 2);
  }

  if (
    audioFormat !== 1 ||
    bitsPerSample !== 16 ||
    sampleRate <= 0 ||
    numChannels <= 0 ||
    dataOffset < 0 ||
    dataSize <= 0
  ) {
    return null;
  }

  const totalFrames = Math.floor(dataSize / (2 * numChannels));
  const samples = new Float32Array(totalFrames);
  let pos = dataOffset;
  for (let i = 0; i < totalFrames; i += 1) {
    let sum = 0;
    for (let ch = 0; ch < numChannels; ch += 1) {
      sum += view.getInt16(pos, true) / 32768;
      pos += 2;
    }
    samples[i] = sum / numChannels;
  }
  return { samples, sampleRate };
}

async function decodeAudioBlob(blob: Blob): Promise<DecodedPcm> {
  const arrayBuffer = await blob.arrayBuffer();
  const pcm = extractPcm16MonoSamples(arrayBuffer);
  if (pcm) return pcm;

  const audioContext = new AudioContext();
  try {
    const decoded = await audioContext.decodeAudioData(arrayBuffer.slice(0));
    return {
      samples: decoded.getChannelData(0),
      sampleRate: decoded.sampleRate,
    };
  } finally {
    void audioContext.close();
  }
}

function trimSpeechBounds(
  samples: Float32Array,
  sampleRate: number,
): { start: number; end: number } {
  const n = samples.length;
  const winSize = Math.max(32, Math.round(sampleRate * 0.02));
  const hopSize = Math.max(16, Math.round(sampleRate * 0.01));
  if (n <= winSize * 2) return { start: 0, end: n };

  const numFrames = Math.max(1, Math.floor((n - winSize) / hopSize) + 1);
  const rms = new Float32Array(numFrames);

  for (let f = 0; f < numFrames; f += 1) {
    const base = f * hopSize;
    let sumSq = 0;
    for (let i = 0; i < winSize; i += 1) {
      const s = samples[base + i];
      sumSq += s * s;
    }
    rms[f] = Math.sqrt(sumSq / winSize);
  }

  const sorted = Array.from(rms).sort((a, b) => a - b);
  const noiseFloor = sorted[Math.floor(sorted.length * 0.15)] ?? 0;
  const peakRms = sorted[sorted.length - 1] ?? 0;

  if (peakRms - noiseFloor < 1e-4) {
    return { start: 0, end: n };
  }

  // Low threshold preserves soft aspirated consonants such as German initial "H"
  const threshold = noiseFloor + (peakRms - noiseFloor) * 0.03;
  let first = 0;
  let last = numFrames - 1;
  while (first < numFrames && rms[first] < threshold) first += 1;
  while (last > first && rms[last] < threshold) last -= 1;

  const padSamples = Math.round(sampleRate * 0.04);
  const start = Math.max(0, first * hopSize - padSamples);
  const end = Math.min(n, last * hopSize + winSize + padSamples);

  if (end - start < winSize * 2) {
    return { start: 0, end: n };
  }

  return { start, end };
}

function estimatePitchHz(
  windowed: Float32Array,
  sampleRate: number,
): number | null {
  // Decimate high sample rates to ~16 kHz for fast, accurate F0 autocorrelation in [75, 420] Hz
  const decim = Math.max(1, Math.floor(sampleRate / 16000));
  const effRate = sampleRate / decim;
  const len = Math.floor(windowed.length / decim);

  const tauMin = Math.max(2, Math.floor(effRate / 420));
  const tauMax = Math.min(len - 3, Math.floor(effRate / 75));
  if (tauMax <= tauMin) return null;

  let sig: Float32Array;
  if (decim === 1) {
    sig = windowed;
  } else {
    sig = new Float32Array(len);
    for (let i = 0; i < len; i += 1) {
      let acc = 0;
      const base = i * decim;
      for (let d = 0; d < decim; d += 1) {
        acc += windowed[base + d];
      }
      sig[i] = acc / decim;
    }
  }

  // Normalized Square Difference Function (NSDF) in [-1, 1]
  const nsdf = new Float32Array(tauMax + 1);
  let passedZero = false;

  for (let tau = 1; tau <= tauMax; tau += 1) {
    let acf = 0;
    let energySum = 0;
    const limit = len - tau;
    for (let j = 0; j < limit; j += 1) {
      const a = sig[j];
      const b = sig[j + tau];
      acf += a * b;
      energySum += a * a + b * b;
    }
    const r = energySum > 1e-10 ? (2 * acf) / energySum : 0;
    nsdf[tau] = r;
    if (!passedZero && r <= 0) {
      passedZero = true;
    }
  }

  // Collect positive local maxima after the first zero crossing within [tauMin, tauMax]
  let zeroSeen = false;
  for (let tau = 1; tau < tauMin; tau += 1) {
    if (nsdf[tau] <= 0) {
      zeroSeen = true;
      break;
    }
  }

  const peaks: Array<{ tau: number; val: number }> = [];
  let maxPeakVal = 0;

  for (let tau = tauMin; tau <= tauMax; tau += 1) {
    const val = nsdf[tau];
    if (!zeroSeen) {
      if (val <= 0) zeroSeen = true;
      continue;
    }
    if (
      tau > tauMin &&
      tau < tauMax &&
      val > 0 &&
      val >= nsdf[tau - 1] &&
      val > nsdf[tau + 1]
    ) {
      peaks.push({ tau, val });
      if (val > maxPeakVal) maxPeakVal = val;
    }
  }

  if (peaks.length === 0 || maxPeakVal < 0.55) {
    return null;
  }

  const minSignificant = Math.max(0.55, maxPeakVal * 0.85);
  const chosen = peaks.find((p) => p.val >= minSignificant);
  if (!chosen) return null;

  // Parabolic interpolation around peak lag for smooth sub-sample F0
  const { tau } = chosen;
  const y0 = nsdf[tau - 1];
  const y1 = nsdf[tau];
  const y2 = nsdf[tau + 1];
  const denom = 2 * (y0 - 2 * y1 + y2);
  const delta = Math.abs(denom) > 1e-10 ? clamp((y0 - y2) / denom, -0.5, 0.5) : 0;
  const refinedTau = tau + delta;

  if (refinedTau <= 0) return null;
  const f0 = effRate / refinedTau;
  return f0 >= 75 && f0 <= 420 ? f0 : null;
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[mid];
  return (sorted[mid - 1] + sorted[mid]) / 2;
}

function buildEmptyProfile(frameCount: number, durationSec: number): PronunciationProfile {
  const count = Math.max(2, frameCount);
  const frames: AcousticFrame[] = Array.from({ length: count }, (_, i) => ({
    t: i / (count - 1),
    energy: 0,
    pitchNorm: null,
    breathiness: 0,
    voiced: false,
  }));
  return {
    frames,
    durationSec,
    speechStartRatio: 0,
    speechEndRatio: 1,
    hasInitialBreath: false,
  };
}

export async function analyzePronunciation(
  blob: Blob,
  frameCount = 96,
  options: AnalyzePronunciationOptions = {},
): Promise<PronunciationProfile> {
  const { samples, sampleRate } = await decodeAudioBlob(blob);
  const durationSec = sampleRate > 0 ? samples.length / sampleRate : 0;

  if (samples.length === 0 || sampleRate <= 0 || frameCount <= 0) {
    return buildEmptyProfile(Math.max(2, frameCount), durationSec);
  }

  const trimBounds = options.trimBounds ?? false;
  const bounds = trimBounds
    ? trimSpeechBounds(samples, sampleRate)
    : { start: 0, end: samples.length };

  const start = bounds.start;
  const end = Math.max(start + 1, bounds.end);
  const sliceLen = end - start;

  const speechStartRatio = clamp(start / samples.length, 0, 1);
  const speechEndRatio = clamp(end / samples.length, speechStartRatio, 1);

  const winLen = Math.max(64, Math.round(sampleRate * 0.03));
  const halfWin = Math.floor(winLen / 2);
  const hann = new Float32Array(winLen);
  for (let i = 0; i < winLen; i += 1) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (winLen - 1)));
  }

  const rawRms = new Float32Array(frameCount);
  const rawZcr = new Float32Array(frameCount);
  const rawWindowed: Float32Array[] = new Array(frameCount);

  for (let f = 0; f < frameCount; f += 1) {
    const t = frameCount > 1 ? f / (frameCount - 1) : 0;
    const center = Math.round(start + t * (sliceLen - 1));
    const winStart = center - halfWin;

    const windowed = new Float32Array(winLen);
    let sumSq = 0;
    let zeroCrossings = 0;
    let prev = 0;

    for (let i = 0; i < winLen; i += 1) {
      const idx = winStart + i;
      const s = idx >= 0 && idx < samples.length ? samples[idx] : 0;
      sumSq += s * s;
      if (i > 0 && ((prev >= 0 && s < 0) || (prev < 0 && s >= 0))) {
        zeroCrossings += 1;
      }
      prev = s;
      windowed[i] = s * hann[i];
    }

    rawRms[f] = Math.sqrt(sumSq / winLen);
    rawZcr[f] = zeroCrossings / Math.max(1, winLen - 1);
    rawWindowed[f] = windowed;
  }

  // Normalize energy against 95th percentile
  const sortedRms = Array.from(rawRms).sort((a, b) => a - b);
  const p95 = sortedRms[Math.floor((sortedRms.length - 1) * 0.95)] ?? 0;
  const energies = new Float32Array(frameCount);
  for (let f = 0; f < frameCount; f += 1) {
    energies[f] = p95 > 1e-6 ? clamp(rawRms[f] / p95, 0, 1) : 0;
  }

  // Estimate F0 and breathiness per frame
  const f0Values: Array<number | null> = new Array(frameCount).fill(null);
  const breathinessArr = new Float32Array(frameCount);

  for (let f = 0; f < frameCount; f += 1) {
    const energy = energies[f];
    const zcr = rawZcr[f];
    let f0: number | null = null;
    if (energy > 0.08) {
      f0 = estimatePitchHz(rawWindowed[f], sampleRate);
    }
    f0Values[f] = f0;

    if (f0 === null && energy > 0.025 && zcr > 0.12) {
      breathinessArr[f] = clamp(
        energy * 1.4 * clamp((zcr - 0.08) / 0.25, 0, 1),
        0,
        1,
      );
    } else {
      breathinessArr[f] = 0;
    }
  }

  // Speaker-independent pitch normalization in relative semitones
  const validF0 = f0Values.filter((v): v is number => v !== null);
  const semitones: Array<number | null> = new Array(frameCount).fill(null);

  if (validF0.length > 0) {
    const medianF0 = median(validF0);
    for (let f = 0; f < frameCount; f += 1) {
      const f0 = f0Values[f];
      if (f0 !== null && medianF0 > 0) {
        semitones[f] = 12 * Math.log2(f0 / medianF0);
      }
    }

    // 3-point median filter over voiced frames to remove isolated octave jumps
    const medianFiltered: Array<number | null> = new Array(frameCount).fill(null);
    for (let f = 0; f < frameCount; f += 1) {
      const curr = semitones[f];
      if (curr === null) continue;
      const neighbors: number[] = [curr];
      if (f > 0 && semitones[f - 1] !== null) {
        neighbors.push(semitones[f - 1] as number);
      }
      if (f < frameCount - 1 && semitones[f + 1] !== null) {
        neighbors.push(semitones[f + 1] as number);
      }
      medianFiltered[f] = median(neighbors);
    }

    // Gentle [0.25, 0.5, 0.25] smoothing only across contiguous voiced frames
    for (let f = 0; f < frameCount; f += 1) {
      const curr = medianFiltered[f];
      if (curr === null) {
        semitones[f] = null;
        continue;
      }
      const prev = f > 0 ? medianFiltered[f - 1] : null;
      const next = f < frameCount - 1 ? medianFiltered[f + 1] : null;
      let acc = curr * 0.5;
      let weight = 0.5;
      if (prev !== null) {
        acc += prev * 0.25;
        weight += 0.25;
      }
      if (next !== null) {
        acc += next * 0.25;
        weight += 0.25;
      }
      semitones[f] = acc / weight;
    }
  }

  const frames: AcousticFrame[] = Array.from({ length: frameCount }, (_, f) => {
    const semi = semitones[f];
    const voiced = semi !== null;
    return {
      t: frameCount > 1 ? f / (frameCount - 1) : 0,
      energy: energies[f],
      pitchNorm: voiced ? clamp(semi / 7, -1, 1) : null,
      breathiness: breathinessArr[f],
      voiced,
    };
  });

  // Detect significant initial breath before the first voiced peak
  let firstActive = frames.findIndex(
    (fr) => fr.energy > 0.025 || fr.voiced || fr.breathiness > 0.08,
  );
  let lastActive = frames.length - 1;
  while (
    lastActive > firstActive &&
    frames[lastActive].energy <= 0.025 &&
    !frames[lastActive].voiced &&
    frames[lastActive].breathiness <= 0.08
  ) {
    lastActive -= 1;
  }

  let hasInitialBreath = false;
  if (firstActive >= 0 && lastActive >= firstActive) {
    const activeSpan = lastActive - firstActive + 1;
    const windowEnd = Math.min(
      lastActive,
      firstActive + Math.ceil(activeSpan * 0.25),
    );
    const firstVoiced = frames.findIndex(
      (fr, idx) => idx >= firstActive && fr.voiced,
    );
    const breathLimit =
      firstVoiced >= 0 ? Math.min(windowEnd, firstVoiced - 1) : windowEnd;

    let breathFrames = 0;
    for (let i = firstActive; i <= breathLimit; i += 1) {
      if (frames[i].breathiness > 0.18) {
        breathFrames += 1;
      }
    }
    hasInitialBreath = breathFrames >= 2;
  }

  return {
    frames,
    durationSec,
    speechStartRatio,
    speechEndRatio,
    hasInitialBreath,
  };
}
