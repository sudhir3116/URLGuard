import { useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  AlertCircle,
  ArrowRight,
  Loader2,
  Radar,
  Search,
  ShieldAlert,
} from 'lucide-react';
import ThreatNetworkCanvas from '../components/ThreatNetworkCanvas';
import { useScans } from '../context/ScanContext';

const PIPELINE_STAGES = [
  '1. Lexical Features (24)',
  '2. RF + Isotonic Calibration',
  '3. SHAP TreeExplainer',
  '4. MySQL Persistence',
];

export default function DashboardPage() {
  const navigate = useNavigate();
  const {
    scans,
    totalScans,
    activeScan,
    scanning,
    scanError,
    setScanError,
    submitUrlScan,
    selectScan,
  } = useScans();

  const [urlInput, setUrlInput] = useState('');
  const [includeExplanation, setIncludeExplanation] = useState(true);
  const [topK, setTopK] = useState(5);

  const stats = useMemo(() => {
    const maliciousCount = scans.filter((s) =>
      ['phishing', 'malware', 'defacement'].includes(
        String(s.verdict || s.predicted_class).toLowerCase(),
      ),
    ).length;
    const uncertainCount = scans.filter((s) => Boolean(s.abstained)).length;
    const avgRisk =
      scans.length > 0
        ? scans.reduce((acc, s) => acc + Number(s.risk_score || 0), 0) /
          scans.length
        : 0;
    return { maliciousCount, uncertainCount, avgRisk };
  }, [scans]);

  async function handleScanSubmit(e) {
    e.preventDefault();
    setScanError('');
    const cleaned = urlInput.trim();
    if (!cleaned) {
      setScanError('Please enter a URL to analyze.');
      return;
    }
    try {
      await submitUrlScan({
        url: cleaned,
        include_explanation: includeExplanation,
        top_k: topK,
      });
      setUrlInput('');
      navigate('/analysis');
    } catch {
      // Error surfaced via scanError in context
    }
  }

  async function handleInspectNode(scanId) {
    await selectScan(scanId);
    navigate('/analysis');
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
    >
      <div className="module-header">
        <div>
          <div className="module-kicker">COMMAND CENTRE // REAL-TIME TELEMETRY</div>
          <h2 className="module-title">Threat Intelligence Console</h2>
          <p className="module-subtitle">
            Submit any URL for scheme-agnostic lexical inspection, isotonic probability calibration, and SHAP attribution.
          </p>
        </div>
      </div>

      <div className="command-hero">
        <section className="cyber-panel cyber-panel-accent" aria-label="URL Threat Scanner">
          <h3 className="panel-heading">
            <Search size={18} color="#22d3ee" />
            Live URL Scanner
          </h3>

          {scanError && (
            <div className="alert alert-error" role="alert">
              <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
              <span>{scanError}</span>
            </div>
          )}

          <form onSubmit={handleScanSubmit}>
            <div className="scan-form">
              <div className="scan-input-wrap">
                <input
                  type="text"
                  className="form-input mono"
                  placeholder="http://secure-login.example.com/auth?id=1"
                  value={urlInput}
                  onChange={(e) => setUrlInput(e.target.value)}
                  aria-label="URL to analyze"
                />
              </div>
              <button
                type="submit"
                className="btn btn-primary"
                disabled={scanning}
              >
                {scanning ? (
                  <>
                    <Loader2 className="spin" size={18} />
                    Analyzing...
                  </>
                ) : (
                  <>
                    <Radar size={18} />
                    Scan URL
                  </>
                )}
              </button>
            </div>

            <div className="scan-options">
              <label className="checkbox-label">
                <input
                  type="checkbox"
                  checked={includeExplanation}
                  onChange={(e) => setIncludeExplanation(e.target.checked)}
                />
                Include SHAP &amp; URL X-ray
              </label>

              {includeExplanation && (
                <label>
                  Top features:
                  <select
                    className="select-compact"
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                  >
                    <option value={3}>3</option>
                    <option value={5}>5</option>
                    <option value={10}>10</option>
                    <option value={15}>15</option>
                  </select>
                </label>
              )}
            </div>
          </form>

          {scanning && (
            <motion.div
              className="scan-pipeline-progress"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
            >
              <div style={{ fontSize: '0.82rem', color: 'var(--cyan)', fontWeight: 600 }}>
                Executing ML &amp; Explainability Pipeline...
              </div>
              <div className="pipeline-steps-row">
                {PIPELINE_STAGES.map((stage) => (
                  <span key={stage} className="pipeline-chip active">
                    {stage}
                  </span>
                ))}
              </div>
            </motion.div>
          )}

          {!scanning && activeScan && (
            <div
              style={{
                marginTop: '1.15rem',
                paddingTop: '1rem',
                borderTop: '1px solid var(--border)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: '0.75rem',
                flexWrap: 'wrap',
              }}
            >
              <div style={{ minWidth: 0 }}>
                <div className="kpi-label">Latest Inspection</div>
                <div
                  className="mono"
                  style={{
                    fontSize: '0.84rem',
                    color: 'var(--text)',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    whiteSpace: 'nowrap',
                    maxWidth: '420px',
                  }}
                >
                  {activeScan.url}
                </div>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                <span
                  className={`badge badge-${String(
                    activeScan.verdict || activeScan.predicted_class,
                  ).toLowerCase()}`}
                >
                  {activeScan.verdict || activeScan.predicted_class}
                </span>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => navigate('/analysis')}
                >
                  Open X-ray
                  <ArrowRight size={15} />
                </button>
              </div>
            </div>
          )}
        </section>

        <section className="cyber-panel" aria-label="Threat Network Visualization">
          <h3 className="panel-heading">
            <ShieldAlert size={18} color="#22d3ee" />
            Active Threat Topology
          </h3>
          <ThreatNetworkCanvas scans={scans} onInspectScan={handleInspectNode} />
        </section>
      </div>

      <section className="kpi-strip" aria-label="Overview statistics">
        <div className="kpi-tile">
          <div className="kpi-label">Saved Scans (MySQL)</div>
          <div className="kpi-value">{totalScans}</div>
          <div className="kpi-sub">Authenticated user workspace</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Malicious Flagged</div>
          <div className="kpi-value" style={{ color: '#fca5a5' }}>
            {stats.maliciousCount}
          </div>
          <div className="kpi-sub">Phishing / Malware / Defacement</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Uncertain Verdicts</div>
          <div className="kpi-value" style={{ color: '#fcd34d' }}>
            {stats.uncertainCount}
          </div>
          <div className="kpi-sub">Confidence below 75% gate</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Mean Risk Indicator</div>
          <div className="kpi-value" style={{ color: 'var(--cyan)' }}>
            {stats.avgRisk.toFixed(1)}
          </div>
          <div className="kpi-sub">Scale 0–100 (lexical index)</div>
        </div>
      </section>
    </motion.div>
  );
}
