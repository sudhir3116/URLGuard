import { motion } from 'framer-motion';

function gaugeColor(score) {
  if (score >= 80) return '#ef4444';
  if (score >= 50) return '#f59e0b';
  if (score >= 20) return '#3b82f6';
  return '#10b981';
}

export default function RiskGauge({ score = 0, level = 'Low' }) {
  const clamped = Math.max(0, Math.min(100, Number(score) || 0));
  const color = gaugeColor(clamped);

  // Semicircle path radius = 78, circumference = pi * 78 ~= 245.04
  const radius = 78;
  const arcLength = Math.PI * radius;
  const dashOffset = arcLength * (1 - clamped / 100);

  return (
    <div className="gauge-card">
      <svg viewBox="0 0 200 125" width="220" height="135" aria-label={`Risk gauge ${clamped.toFixed(1)} out of 100`}>
        {/* Background track */}
        <path
          d="M 22 104 A 78 78 0 0 1 178 104"
          fill="none"
          stroke="rgba(56, 189, 248, 0.14)"
          strokeWidth="14"
          strokeLinecap="round"
        />
        {/* Animated value arc */}
        <motion.path
          d="M 22 104 A 78 78 0 0 1 178 104"
          fill="none"
          stroke={color}
          strokeWidth="14"
          strokeLinecap="round"
          strokeDasharray={arcLength}
          initial={{ strokeDashoffset: arcLength }}
          animate={{ strokeDashoffset: dashOffset }}
          transition={{ duration: 0.85, ease: 'easeOut' }}
        />
        <text
          x="100"
          y="82"
          textAnchor="middle"
          fill="#eef4ff"
          fontSize="26"
          fontWeight="700"
          fontFamily="Space Grotesk, sans-serif"
        >
          {clamped.toFixed(1)}
        </text>
        <text
          x="100"
          y="102"
          textAnchor="middle"
          fill="#9fb0d0"
          fontSize="10"
          fontFamily="JetBrains Mono, monospace"
        >
          RISK INDICATOR / 100
        </text>
      </svg>
      <span className={`badge badge-${String(level).toLowerCase()}`}>{level}</span>
    </div>
  );
}
