import { useId } from "react";

interface VenusMarkProps {
  dark?: boolean;
  className?: string;
}

export function VenusMark({ dark = true, className = "h-6 w-6" }: VenusMarkProps) {
  const gradId = useId();
  const stopA = dark ? "#a78bfa" : "#7c3aed";
  const stopB = dark ? "#38bdf8" : "#0ea5e9";
  const orbitStroke = dark ? "#a78bfa" : "#7c3aed";
  const satFill = dark ? "#38bdf8" : "#0ea5e9";
  const vStroke = dark ? "#0f172a" : "#ffffff";

  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 120 120"
      role="img"
      aria-label="Venus Insight"
      className={className}
    >
      <defs>
        <linearGradient id={gradId} x1="10" y1="10" x2="110" y2="110" gradientUnits="userSpaceOnUse">
          <stop stopColor={stopA} />
          <stop offset="1" stopColor={stopB} />
        </linearGradient>
      </defs>
      <circle cx="60" cy="60" r="29" fill={`url(#${gradId})`} />
      <ellipse
        cx="60"
        cy="60"
        rx="49"
        ry="19"
        fill="none"
        stroke={orbitStroke}
        strokeWidth="7"
        transform="rotate(-18 60 60)"
      />
      <circle cx="103" cy="39" r="6" fill={satFill} />
      <path
        d="M48 48 60 78 74 48"
        fill="none"
        stroke={vStroke}
        strokeWidth="8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
