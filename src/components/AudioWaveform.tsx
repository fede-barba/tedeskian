import { useEffect, useRef } from 'react';
import type { AcousticFrame, PronunciationProfile } from '../lib/waveform';

export interface SyllableMarker {
  label: string;
  /** Intervallo normalizzato [0..1] */
  start: number;
  end: number;
  stressed?: boolean;
  isBreath?: boolean;
}

export interface AudioWaveformProps {
  profile?: PronunciationProfile | null;
  referenceProfile?: PronunciationProfile | null;
  syllables?: SyllableMarker[];
  analyser?: AnalyserNode | null;
  progress?: number | null;
  accent?: 'emerald' | 'rose' | 'amber';
  height?: number;
  label?: string;
  onClick?: () => void;
}

const ACCENT_COLORS = {
  emerald: {
    stroke: '#34d399',
    glow: 'rgba(52, 211, 153, 0.22)',
    playhead: '#6ee7b7',
    activeLabel: '#6ee7b7',
    hover: 'hover:border-emerald-500/40',
  },
  rose: {
    stroke: '#fb7185',
    glow: 'rgba(251, 113, 133, 0.22)',
    playhead: '#fda4af',
    activeLabel: '#fda4af',
    hover: 'hover:border-rose-500/40',
  },
  amber: {
    stroke: '#fbbf24',
    glow: 'rgba(251, 191, 36, 0.22)',
    playhead: '#fcd34d',
    activeLabel: '#fcd34d',
    hover: 'hover:border-amber-500/40',
  },
} as const;

interface Point2D {
  x: number;
  y: number;
  energy: number;
}

function getVoicedSegments(
  frames: AcousticFrame[],
  width: number,
  plotMidY: number,
  plotHeight: number,
): Point2D[][] {
  const segments: Point2D[][] = [];
  let current: Point2D[] = [];
  const pitchRange = plotHeight * 0.42;

  for (let i = 0; i < frames.length; i += 1) {
    const fr = frames[i];
    if (fr.voiced && fr.pitchNorm !== null) {
      current.push({
        x: fr.t * width,
        y: plotMidY - fr.pitchNorm * pitchRange,
        energy: fr.energy,
      });
    } else if (current.length > 0) {
      segments.push(current);
      current = [];
    }
  }
  if (current.length > 0) {
    segments.push(current);
  }
  return segments;
}

function traceSmoothSegment(ctx: CanvasRenderingContext2D, pts: Point2D[]) {
  if (pts.length === 0) return;
  ctx.beginPath();
  ctx.moveTo(pts[0].x, pts[0].y);
  if (pts.length === 1) {
    ctx.lineTo(pts[0].x + 0.1, pts[0].y);
    return;
  }
  if (pts.length === 2) {
    ctx.lineTo(pts[1].x, pts[1].y);
    return;
  }
  for (let i = 1; i < pts.length - 1; i += 1) {
    const xc = (pts[i].x + pts[i + 1].x) / 2;
    const yc = (pts[i].y + pts[i + 1].y) / 2;
    ctx.quadraticCurveTo(pts[i].x, pts[i].y, xc, yc);
  }
  const last = pts[pts.length - 1];
  ctx.lineTo(last.x, last.y);
}

function drawBreathCloud(
  ctx: CanvasRenderingContext2D,
  frames: AcousticFrame[],
  width: number,
  plotMidY: number,
  plotHeight: number,
  isReference: boolean,
) {
  const n = frames.length;
  if (n < 2) return;
  const barStep = width / (n - 1);
  const maxHalfH = plotHeight * 0.38;

  ctx.save();
  if (isReference) {
    ctx.setLineDash([2, 3]);
  }

  for (let i = 0; i < n; i += 1) {
    const b = frames[i].breathiness;
    if (b <= 0.08) continue;

    const x = frames[i].t * width;
    const halfH = Math.max(4, b * maxHalfH);
    const alpha = isReference ? Math.min(0.22, b * 0.25) : Math.min(0.45, 0.14 + b * 0.36);

    const grad = ctx.createLinearGradient(0, plotMidY - halfH, 0, plotMidY + halfH);
    if (isReference) {
      grad.addColorStop(0, 'rgba(148, 163, 184, 0)');
      grad.addColorStop(0.5, `rgba(148, 163, 184, ${alpha})`);
      grad.addColorStop(1, 'rgba(148, 163, 184, 0)');
    } else {
      grad.addColorStop(0, 'rgba(56, 189, 248, 0)');
      grad.addColorStop(0.5, `rgba(56, 189, 248, ${alpha})`);
      grad.addColorStop(1, 'rgba(56, 189, 248, 0)');
    }

    ctx.strokeStyle = grad;
    ctx.lineWidth = Math.max(1.5, Math.min(3.5, barStep * 0.72));
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(x, plotMidY - halfH);
    ctx.lineTo(x, plotMidY + halfH);
    ctx.stroke();

    // Subtle air mist particles for primary breath cloud
    if (!isReference && i % 2 === 0 && b > 0.14) {
      const offset = ((i * 7) % 5 - 2) * (halfH * 0.28);
      ctx.fillStyle = `rgba(125, 211, 252, ${Math.min(0.55, b * 0.6)})`;
      ctx.beginPath();
      ctx.arc(x, plotMidY + offset, 1.3, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  ctx.restore();
}

function drawReferenceLayer(
  ctx: CanvasRenderingContext2D,
  profile: PronunciationProfile,
  width: number,
  plotMidY: number,
  plotHeight: number,
) {
  drawBreathCloud(ctx, profile.frames, width, plotMidY, plotHeight, true);

  const segments = getVoicedSegments(profile.frames, width, plotMidY, plotHeight);
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = 'rgba(161, 161, 170, 0.45)';
  ctx.lineWidth = 1.5;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (const seg of segments) {
    traceSmoothSegment(ctx, seg);
    ctx.stroke();
  }
  ctx.restore();
}

function drawPrimaryLayer(
  ctx: CanvasRenderingContext2D,
  profile: PronunciationProfile,
  width: number,
  plotMidY: number,
  plotHeight: number,
  palette: (typeof ACCENT_COLORS)[keyof typeof ACCENT_COLORS],
) {
  drawBreathCloud(ctx, profile.frames, width, plotMidY, plotHeight, false);

  const segments = getVoicedSegments(profile.frames, width, plotMidY, plotHeight);
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Energy-modulated glow pass
  ctx.strokeStyle = palette.glow;
  for (const seg of segments) {
    if (seg.length === 1) {
      ctx.fillStyle = palette.glow;
      ctx.beginPath();
      ctx.arc(seg[0].x, seg[0].y, (3 + seg[0].energy * 5) / 2, 0, Math.PI * 2);
      ctx.fill();
      continue;
    }

    for (let i = 0; i < seg.length - 1; i += 1) {
      const p0 = seg[i];
      const p1 = seg[i + 1];
      const energy = (p0.energy + p1.energy) / 2;
      ctx.lineWidth = 3 + energy * 5;
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(p1.x, p1.y);
      ctx.stroke();
    }
  }

  // Crisp primary F0 curve
  ctx.strokeStyle = palette.stroke;
  ctx.lineWidth = 2.5;
  for (const seg of segments) {
    if (seg.length === 1) {
      ctx.fillStyle = palette.stroke;
      ctx.beginPath();
      ctx.arc(seg[0].x, seg[0].y, 2, 0, Math.PI * 2);
      ctx.fill();
      continue;
    }
    traceSmoothSegment(ctx, seg);
    ctx.stroke();
  }

  ctx.restore();
}

export function AudioWaveform({
  profile = null,
  referenceProfile = null,
  syllables,
  analyser = null,
  progress = null,
  accent = 'emerald',
  height = 56,
  label,
  onClick,
}: AudioWaveformProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const palette = ACCENT_COLORS[accent];

  // Live 60fps oscilloscope when analyser is provided
  useEffect(() => {
    if (!analyser) return;
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const buffer = new Float32Array(analyser.fftSize);
    let rafId = 0;

    const drawLive = () => {
      const dpr = window.devicePixelRatio || 1;
      const cssWidth = canvas.clientWidth || 320;
      const cssHeight = height;

      if (
        canvas.width !== Math.round(cssWidth * dpr) ||
        canvas.height !== Math.round(cssHeight * dpr)
      ) {
        canvas.width = Math.round(cssWidth * dpr);
        canvas.height = Math.round(cssHeight * dpr);
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssWidth, cssHeight);

      const midY = cssHeight / 2;

      // Center guide line
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, midY);
      ctx.lineTo(cssWidth, midY);
      ctx.stroke();

      analyser.getFloatTimeDomainData(buffer);

      // Draw crisp real-time oscilloscope wave
      ctx.beginPath();
      const slice = cssWidth / buffer.length;
      for (let i = 0; i < buffer.length; i += 1) {
        const x = i * slice;
        const amplified = Math.max(-1, Math.min(1, buffer[i] * 2.8));
        const y = midY + amplified * (midY - 4);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = palette.stroke;
      ctx.lineWidth = 2;
      ctx.lineJoin = 'round';
      ctx.stroke();

      rafId = requestAnimationFrame(drawLive);
    };

    rafId = requestAnimationFrame(drawLive);
    return () => cancelAnimationFrame(rafId);
  }, [analyser, height, palette.stroke]);

  // Pronunciation visualizer renderer (Pitch F0 + Breath cloud + Playhead + Syllable markers)
  useEffect(() => {
    if (analyser) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const render = () => {
      const dpr = window.devicePixelRatio || 1;
      const cssWidth = canvas.clientWidth || 320;
      const cssHeight = height;

      if (
        canvas.width !== Math.round(cssWidth * dpr) ||
        canvas.height !== Math.round(cssHeight * dpr)
      ) {
        canvas.width = Math.round(cssWidth * dpr);
        canvas.height = Math.round(cssHeight * dpr);
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssWidth, cssHeight);

      const hasSyllables = Boolean(syllables && syllables.length > 0);
      const labelBandHeight = hasSyllables ? 18 : 0;
      const plotHeight = Math.max(20, cssHeight - labelBandHeight);
      const plotMidY = plotHeight / 2;

      // Subtle center baseline (0 semitones)
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, plotMidY);
      ctx.lineTo(cssWidth, plotMidY);
      ctx.stroke();

      // Subtle vertical syllable separators
      if (hasSyllables && syllables) {
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
        ctx.lineWidth = 1;
        for (let i = 1; i < syllables.length; i += 1) {
          const sepX = syllables[i].start * cssWidth;
          ctx.beginPath();
          ctx.moveTo(sepX, 2);
          ctx.lineTo(sepX, plotHeight - 2);
          ctx.stroke();
        }
      }

      // Layer 1: Reference model profile (dashed F0 + muted breath)
      if (referenceProfile && referenceProfile.frames.length >= 2) {
        drawReferenceLayer(ctx, referenceProfile, cssWidth, plotMidY, plotHeight);
      }

      // Layers 2 & 3: Primary breath cloud + F0 pitch curve
      if (profile && profile.frames.length >= 2) {
        if (progress === null) {
          drawPrimaryLayer(
            ctx,
            profile,
            cssWidth,
            plotMidY,
            plotHeight,
            palette,
          );
        } else {
          const playX = Math.max(0, Math.min(cssWidth, progress * cssWidth));

          // Unplayed portion (dimmed)
          ctx.save();
          ctx.globalAlpha = 0.35;
          drawPrimaryLayer(
            ctx,
            profile,
            cssWidth,
            plotMidY,
            plotHeight,
            palette,
          );
          ctx.restore();

          // Played portion (bright, clipped up to playX)
          ctx.save();
          ctx.beginPath();
          ctx.rect(0, 0, playX, plotHeight);
          ctx.clip();
          drawPrimaryLayer(
            ctx,
            profile,
            cssWidth,
            plotMidY,
            plotHeight,
            palette,
          );
          ctx.restore();

          // Crisp vertical playhead
          ctx.strokeStyle = palette.playhead;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(playX, 2);
          ctx.lineTo(playX, plotHeight - 2);
          ctx.stroke();
        }
      }

      // Layer 4: Synchronized syllable markers
      if (hasSyllables && syllables) {
        ctx.save();
        ctx.textAlign = 'center';
        ctx.textBaseline = 'alphabetic';
        const textY = cssHeight - 5;

        for (const syl of syllables) {
          const centerX = ((syl.start + syl.end) / 2) * cssWidth;
          const isActive =
            progress !== null && progress >= syl.start && progress <= syl.end;

          if (isActive) {
            ctx.font = '700 10px ui-sans-serif, system-ui, sans-serif';
            ctx.fillStyle = syl.isBreath ? '#7dd3fc' : palette.activeLabel;
          } else if (syl.isBreath) {
            ctx.font = 'italic 500 10px ui-sans-serif, system-ui, sans-serif';
            ctx.fillStyle = 'rgba(125, 211, 252, 0.72)';
          } else if (syl.stressed) {
            ctx.font = '600 10px ui-sans-serif, system-ui, sans-serif';
            ctx.fillStyle = 'rgba(228, 228, 231, 0.85)';
          } else {
            ctx.font = '500 10px ui-sans-serif, system-ui, sans-serif';
            ctx.fillStyle = 'rgba(161, 161, 170, 0.72)';
          }

          ctx.fillText(syl.label, centerX, textY);
        }
        ctx.restore();
      }
    };

    render();
    const observer = new ResizeObserver(render);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [analyser, height, palette, profile, progress, referenceProfile, syllables]);

  const canvasEl = (
    <canvas
      ref={canvasRef}
      style={{ height: `${height}px` }}
      className="block w-full"
      aria-hidden="true"
    />
  );

  if (onClick) {
    return (
      <button
        type="button"
        onClick={onClick}
        aria-label={label ?? 'Riproduci pronuncia'}
        className={`w-full rounded-xl border border-zinc-800/90 bg-[#12151a] px-3 py-2 transition-colors ${palette.hover}`}
      >
        {canvasEl}
      </button>
    );
  }

  return (
    <div
      role="img"
      aria-label={label ?? 'Visualizzatore pronuncia'}
      className="w-full rounded-xl border border-zinc-800/90 bg-[#12151a] px-3 py-2"
    >
      {canvasEl}
    </div>
  );
}
