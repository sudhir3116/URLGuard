import { useMemo, useState } from 'react';
import { motion } from 'framer-motion';

function nodeColor(verdict) {
  const v = String(verdict || '').toLowerCase();
  if (v === 'benign') return '#10b981';
  if (v === 'uncertain' || v === 'defacement') return '#f59e0b';
  if (v === 'phishing' || v === 'malware') return '#ef4444';
  return '#22d3ee';
}

const DEFAULT_TAXONOMY_NODES = [
  { id: 't1', label: 'benign', sub: 'Lexical safe baseline', verdict: 'benign' },
  { id: 't2', label: 'phishing', sub: 'Credential & spoof cues', verdict: 'phishing' },
  { id: 't3', label: 'malware', sub: 'Payload & IPv4 cues', verdict: 'malware' },
  { id: 't4', label: 'defacement', sub: 'Path tampering cues', verdict: 'defacement' },
  { id: 't5', label: 'Uncertain', sub: 'Confidence < 75% gate', verdict: 'uncertain' },
];

export default function ThreatNetworkCanvas({ scans = [], onInspectScan }) {
  const [selectedNode, setSelectedNode] = useState(null);

  const nodes = useMemo(() => {
    const source =
      scans.length > 0
        ? scans.slice(0, 6).map((s) => ({
            id: String(s.id),
            label: s.url.replace(/^https?:\/\//i, '').slice(0, 24),
            sub: `${s.verdict || s.predicted_class} • ${(Number(s.confidence || 0) * 100).toFixed(0)}%`,
            verdict: s.verdict || s.predicted_class,
            scan: s,
          }))
        : DEFAULT_TAXONOMY_NODES;

    const cx = 220;
    const cy = 145;
    const rx = 148;
    const ry = 95;
    return source.map((item, i) => {
      const angle = (i / source.length) * Math.PI * 2 - Math.PI / 2;
      return {
        ...item,
        x: cx + Math.cos(angle) * rx,
        y: cy + Math.sin(angle) * ry,
      };
    });
  }, [scans]);

  return (
    <div className="network-canvas-wrap">
      <svg
        viewBox="0 0 440 290"
        width="100%"
        height="290"
        role="img"
        aria-label="Interactive ML threat telemetry network"
      >
        <defs>
          <radialGradient id="coreGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.45" />
            <stop offset="100%" stopColor="#3b82f6" stopOpacity="0" />
          </radialGradient>
        </defs>

        {/* Radar rings */}
        <circle cx="220" cy="145" r="56" fill="none" stroke="rgba(34,211,238,0.16)" strokeDasharray="4 4" />
        <circle cx="220" cy="145" r="105" fill="none" stroke="rgba(59,130,246,0.14)" />
        <circle cx="220" cy="145" r="145" fill="none" stroke="rgba(139,92,246,0.12)" strokeDasharray="2 6" />

        {/* Radar sweep pulse */}
        <motion.circle
          cx="220"
          cy="145"
          r="26"
          fill="none"
          stroke="#22d3ee"
          strokeWidth="1.5"
          initial={{ r: 24, opacity: 0.7 }}
          animate={{ r: 145, opacity: 0 }}
          transition={{ duration: 3.4, repeat: Infinity, ease: 'easeOut' }}
        />

        {/* Connections & animated data particles */}
        {nodes.map((node, idx) => {
          const strokeColor = nodeColor(node.verdict);
          return (
            <g key={`edge-${node.id}`}>
              <line
                x1="220"
                y1="145"
                x2={node.x}
                y2={node.y}
                stroke={strokeColor}
                strokeOpacity="0.35"
                strokeWidth="1.5"
              />
              <motion.circle
                r="2.8"
                fill={strokeColor}
                initial={{ cx: 220, cy: 145, opacity: 0.9 }}
                animate={{
                  cx: [220, node.x],
                  cy: [145, node.y],
                  opacity: [0.2, 1, 0.2],
                }}
                transition={{
                  duration: 2.2 + (idx % 3) * 0.4,
                  repeat: Infinity,
                  ease: 'easeInOut',
                  delay: idx * 0.25,
                }}
              />
            </g>
          );
        })}

        {/* Central ML Core */}
        <circle cx="220" cy="145" r="42" fill="url(#coreGlow)" />
        <circle cx="220" cy="145" r="24" fill="#070d1d" stroke="#22d3ee" strokeWidth="2" />
        <text
          x="220"
          y="142"
          textAnchor="middle"
          fill="#eef4ff"
          fontSize="9"
          fontWeight="700"
          fontFamily="Space Grotesk, sans-serif"
        >
          RF + SHAP
        </text>
        <text
          x="220"
          y="154"
          textAnchor="middle"
          fill="#22d3ee"
          fontSize="7"
          fontFamily="JetBrains Mono, monospace"
        >
          CALIBRATED
        </text>

        {/* Satellite nodes */}
        {nodes.map((node) => {
          const col = nodeColor(node.verdict);
          const isSelected = selectedNode?.id === node.id;
          return (
            <g
              key={node.id}
              style={{ cursor: 'pointer' }}
              onMouseEnter={() => setSelectedNode(node)}
              onClick={() => {
                setSelectedNode(node);
                if (node.scan && onInspectScan) {
                  onInspectScan(node.scan.id);
                }
              }}
            >
              <circle
                cx={node.x}
                cy={node.y}
                r={isSelected ? 11 : 8}
                fill="#070d1d"
                stroke={col}
                strokeWidth="2.2"
              />
              <circle cx={node.x} cy={node.y} r="3.5" fill={col} />
              <text
                x={node.x}
                y={node.y + 20}
                textAnchor="middle"
                fill="#cbd5e1"
                fontSize="8.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {node.label.length > 18 ? `${node.label.slice(0, 17)}…` : node.label}
              </text>
            </g>
          );
        })}
      </svg>

      <div className="network-node-inspector">
        {selectedNode ? (
          <>
            <span className="mono" style={{ color: '#eef4ff' }}>
              {selectedNode.label}
            </span>
            <span style={{ color: nodeColor(selectedNode.verdict), fontWeight: 600 }}>
              {selectedNode.sub}
            </span>
          </>
        ) : (
          <span style={{ color: 'var(--text-muted)' }}>
            {scans.length > 0
              ? 'Hover or click any node to inspect a recent scan in URL Analysis.'
              : 'Displaying active 4-class + Uncertain taxonomy. Run a scan to populate live nodes.'}
          </span>
        )}
      </div>
    </div>
  );
}
