import { useId, type MouseEvent, type ReactNode } from 'react';
import { Check, Play, Star } from 'lucide-react';

export type PlatformVariant = 'emerald' | 'amber' | 'slate';

export interface CircularPlatformProps {
  onClick?: (event: MouseEvent<HTMLButtonElement>) => void;
  ariaLabel?: string;
  variant?: PlatformVariant;
  icon?: ReactNode;
  disabled?: boolean;
}

const VARIANT_PALETTE: Record<
  PlatformVariant,
  {
    topGradientStart: string;
    topGradientEnd: string;
    rimStroke: string;
    innerRing: string;
    sideStart: string;
    sideMid: string;
    sideEnd: string;
    bottomLip: string;
    glow: string;
    iconColor: string;
    focusRing: string;
  }
> = {
  emerald: {
    topGradientStart: '#34b876',
    topGradientEnd: '#1f8a54',
    rimStroke: '#52d694',
    innerRing: '#197546',
    sideStart: '#187244',
    sideMid: '#125a35',
    sideEnd: '#0d4327',
    bottomLip: '#092f1b',
    glow: 'rgba(45, 198, 120, 0.28)',
    iconColor: '#f8fafc',
    focusRing: 'focus-visible:ring-emerald-400/70',
  },
  amber: {
    topGradientStart: '#f5b027',
    topGradientEnd: '#d4820a',
    rimStroke: '#fcd066',
    innerRing: '#b66b06',
    sideStart: '#b86c07',
    sideMid: '#945304',
    sideEnd: '#733e03',
    bottomLip: '#522b02',
    glow: 'rgba(245, 176, 39, 0.3)',
    iconColor: '#fffbeb',
    focusRing: 'focus-visible:ring-amber-400/70',
  },
  slate: {
    topGradientStart: '#525861',
    topGradientEnd: '#3b4048',
    rimStroke: '#6b727d',
    innerRing: '#2d3138',
    sideStart: '#333840',
    sideMid: '#262a30',
    sideEnd: '#1c1f24',
    bottomLip: '#121417',
    glow: 'rgba(180, 188, 200, 0.18)',
    iconColor: '#d4d8df',
    focusRing: 'focus-visible:ring-zinc-400/70',
  },
};

export function CircularPlatform({
  onClick,
  ariaLabel = 'Tappa circolare',
  variant = 'slate',
  icon,
  disabled = false,
}: CircularPlatformProps) {
  const palette = VARIANT_PALETTE[variant];
  const uid = useId();

  const defaultIcon =
    variant === 'emerald' ? (
      <Check size={28} strokeWidth={3.2} color={palette.iconColor} />
    ) : variant === 'amber' ? (
      <Star
        size={26}
        strokeWidth={2.2}
        color={palette.iconColor}
        fill={palette.iconColor}
        x={1}
        y={1}
      />
    ) : (
      <Play
        size={24}
        strokeWidth={2.2}
        color={palette.iconColor}
        fill={palette.iconColor}
        x={3}
        y={2}
      />
    );

  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      aria-label={ariaLabel}
      className={`group relative inline-flex select-none items-center justify-center rounded-full bg-transparent p-2 outline-none focus-visible:ring-2 ${palette.focusRing} focus-visible:ring-offset-4 focus-visible:ring-offset-[#191b1e] disabled:cursor-not-allowed disabled:opacity-60`}
    >
      <svg
        width="136"
        height="104"
        viewBox="0 0 136 104"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className="overflow-visible"
      >
        <defs>
          <linearGradient
            id={`${uid}-top`}
            x1="68"
            y1="14"
            x2="68"
            y2="74"
            gradientUnits="userSpaceOnUse"
          >
            <stop offset="0%" stopColor={palette.topGradientStart} />
            <stop offset="100%" stopColor={palette.topGradientEnd} />
          </linearGradient>

          <linearGradient
            id={`${uid}-side`}
            x1="12"
            y1="54"
            x2="124"
            y2="54"
            gradientUnits="userSpaceOnUse"
          >
            <stop offset="0%" stopColor={palette.sideEnd} />
            <stop offset="28%" stopColor={palette.sideStart} />
            <stop offset="55%" stopColor={palette.sideMid} />
            <stop offset="100%" stopColor={palette.sideEnd} />
          </linearGradient>

          <radialGradient
            id={`${uid}-shadow`}
            cx="50%"
            cy="50%"
            r="50%"
          >
            <stop offset="0%" stopColor="#000000" stopOpacity="0.62" />
            <stop offset="70%" stopColor="#000000" stopOpacity="0.28" />
            <stop offset="100%" stopColor="#000000" stopOpacity="0" />
          </radialGradient>

          <radialGradient
            id={`${uid}-glow`}
            cx="50%"
            cy="50%"
            r="50%"
          >
            <stop offset="0%" stopColor={palette.glow} />
            <stop offset="100%" stopColor="transparent" />
          </radialGradient>
        </defs>

        {/* Ambient ground shadow */}
        <ellipse
          cx="68"
          cy="74"
          rx="62"
          ry="28"
          fill={`url(#${uid}-shadow)`}
          className="transition-all duration-150 group-hover:opacity-90 group-active:opacity-70"
        />

        {/* Subtle hover glow */}
        <ellipse
          cx="68"
          cy="60"
          rx="66"
          ry="34"
          fill={`url(#${uid}-glow)`}
          className="opacity-0 transition-opacity duration-200 group-hover:opacity-100"
        />

        {/* Fixed 3D base lip */}
        <ellipse cx="68" cy="63" rx="56" ry="30" fill={palette.bottomLip} />

        {/* Fixed extruded cylindrical side wall */}
        <path
          d="M12 46 L12 61 A56 30 0 0 0 124 61 L124 46 Z"
          fill={`url(#${uid}-side)`}
        />

        {/* Movable top cap (lifts slightly on hover, depresses cleanly on click) */}
        <g className="transition-transform duration-100 ease-out group-hover:-translate-y-[2px] group-active:translate-y-[8px]">
          {/* Short skirt attached to cap so hover lift never reveals a seam */}
          <path
            d="M12 44 L12 50 A56 30 0 0 0 124 50 L124 44 Z"
            fill={`url(#${uid}-side)`}
          />

          {/* Outer beveled rim */}
          <ellipse
            cx="68"
            cy="44"
            rx="56"
            ry="30"
            fill={palette.rimStroke}
          />

          {/* Main top circular surface (foreshortened horizontally) */}
          <ellipse
            cx="68"
            cy="44"
            rx="52"
            ry="27"
            fill={`url(#${uid}-top)`}
          />

          {/* Inner recessed groove ring */}
          <ellipse
            cx="68"
            cy="44"
            rx="44"
            ry="22.5"
            fill="none"
            stroke={palette.innerRing}
            strokeWidth="2.2"
            strokeOpacity="0.65"
          />

          {/* Top specular highlight arc */}
          <path
            d="M27 35 A46 23 0 0 1 109 35"
            fill="none"
            stroke="#ffffff"
            strokeWidth="2"
            strokeLinecap="round"
            strokeOpacity="0.28"
          />

          {/* Perspective-aligned icon lying on the horizontal platform */}
          <g transform="translate(68, 44) scale(1, 0.78)">
            <g transform="translate(-14, -14)">{icon ?? defaultIcon}</g>
          </g>
        </g>
      </svg>
    </button>
  );
}
