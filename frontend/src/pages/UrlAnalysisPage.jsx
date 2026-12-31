import { useState } from 'react';
import { motion } from 'framer-motion';
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  Loader2,
  ScanSearch,
  Search,
  ShieldCheck,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import RiskGauge from '../components/RiskGauge';
import UrlXray from '../components/UrlXray';
import { useScans } from '../context/ScanContext';

function badgeClass(value) {
  return `badge badge-${String(value || '').toLowerCase()}`;
}

export default function UrlAnalysisPage() {
  const {
    scans,
    activeScan,
    scanning,
    scanError,
    setScanError,
    submitUrlScan,
    selectScan,
  } = useScans();

  const [urlInput, setUrlInput] = useState('');

  async function handleQuickScan(e) {
    e.preventDefault();
    setScanError('');
    const cleaned = urlInput.trim();
    if (!cleaned) {
      setScanError('Please enter a URL to analyze.');
      return;
    }
    try {
      await submitUrlScan({ url: cleaned, include_explanation: true, top_k: 5 });
      setUrlInput('');
    } catch {
      // handled in context
    }
  }

  const scan = activeScan;
  const topFeatures = scan?.explanation?.top_features || [];
  const probabilities = scan?.probabilities || {};
  const verdict = scan?.verdict || scan?.predicted_class || 'Uncertain';
  const confidencePct = scan ? `${(Number(scan.confidence || 0) * 100).toFixed(1)}%` : '0.0%';
  const thresholdPct = scan ? `${(Number(scan.confidence_threshold ?? 0.75) * 100).toFixed(0)}%` : '75%';

  const shapChartData = topFeatures.map((f) => ({
    feature: f.feature,
    shap: Number(f.shap_value || 0),
    value: f.value,
  }));

  return (
    <motion.div
      initial={{ opacity: 0, x: 16 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ duration: 0.3 }}
    >
      <div className="module-header">
        <div>
          <div className="module-kicker">DEEP INSPECTION // URL X-RAY &amp; SHAP</div>
          <h2 className="module-title">URL Forensic Analysis</h2>
          <p className="module-subtitle">
            Component-level SHAP attribution, calibrated confidence, and dynamic lexical risk gauge.
          </p>
        </div>

        {scans.length > 0 && (
          <div>
            <select
              className="form-input mono"
              style={{ minWidth: 260, fontSize: '0.82rem', padding: '0.55rem 0.75rem' }}
              value={scan?.id || ''}
              onChange={(e) => selectScan(e.target.value)}
              aria-label="Select saved scan to inspect"
            >
              {scans.map((s) => (
                <option key={s.id} value={s.id}>
                  #{s.id} [{s.verdict || s.predicted_class}] {s.url.slice(0, 42)}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      <section className="cyber-panel" style={{ marginBottom: '1.35rem' }}>
        {scanError && (
          <div className="alert alert-error" role="alert">
            <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
            <span>{scanError}</span>
          </div>
        )}
        <form onSubmit={handleQuickScan} className="scan-form">
          <div className="scan-input-wrap">
            <input
              type="text"
              className="form-input mono"
              placeholder="Enter URL for immediate forensic X-ray..."
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
              aria-label="URL for forensic analysis"
            />
          </div>
          <button type="submit" className="btn btn-primary" disabled={scanning}>
            {scanning ? (
              <>
                <Loader2 className="spin" size={17} />
                Scanning...
              </>
            ) : (
              <>
                <Search size={17} />
                Inspect URL
              </>
            )}
          </button>
        </form>
      </section>

      {!scan ? (
        <section className="cyber-panel empty-state">
          <ScanSearch size={36} color="#22d3ee" />
          <p>No scan selected yet. Submit a URL above to launch URL X-ray.</p>
        </section>
      ) : (
        <motion.div
          key={scan.id}
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.25 }}
        >
          {scan.abstained && (
            <div className="alert alert-warning" role="status">
              <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <strong>Verdict: Uncertain</strong> (calibrated confidence {confidencePct} is below{' '}
                {thresholdPct} threshold; raw top class lean: <code>{scan.predicted_class}</code>).{' '}
                {scan.uncertainty_note ||
                  'Uncertain means the model lacks sufficient confidence to classify reliably; it does not mean the URL is safe.'}
              </div>
            </div>
          )}

          <div className="analysis-top-grid">
            <section className="cyber-panel cyber-panel-accent">
              <RiskGauge score={scan.risk_score} level={scan.risk_level} />
              <p className="shap-meta" style={{ textAlign: 'center', marginTop: '0.85rem', marginBottom: 0 }}>
                {scan.risk_note ||
                  'Model-derived lexical risk indicator based on 100 * (1 - P(benign)), not a real-world probability of actual harm.'}
              </p>
            </section>

            <section className="cyber-panel">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem', marginBottom: '1rem' }}>
                <h3 className="panel-heading" style={{ margin: 0 }}>
                  <ShieldCheck size={18} color="#22d3ee" />
                  Verdict Telemetry
                </h3>
                <span className="shap-meta">
                  Scan #{scan.id} • {scan.calibrated ? 'Isotonic Calibrated' : 'Uncalibrated'} •{' '}
                  {new Date(scan.created_at).toLocaleString()}
                </span>
              </div>

              <div className="kpi-strip" style={{ marginBottom: '1rem' }}>
                <div className="kpi-tile">
                  <div className="kpi-label">Verdict</div>
                  <div className="kpi-value" style={{ fontSize: '1.25rem' }}>
                    <span className={badgeClass(verdict)}>{verdict}</span>
                  </div>
                </div>
                <div className="kpi-tile">
                  <div className="kpi-label">Confidence</div>
                  <div className="kpi-value">{confidencePct}</div>
                </div>
                <div className="kpi-tile">
                  <div className="kpi-label">Raw Top Class</div>
                  <div className="kpi-value" style={{ fontSize: '1.15rem', textTransform: 'capitalize' }}>
                    {scan.predicted_class}
                  </div>
                </div>
              </div>

              <UrlXray
                urlComponents={scan.url_components || []}
                globalFeatures={scan.global_features || []}
                explainedClass={scan.predicted_class}
                fallbackUrl={scan.url}
              />
            </section>
          </div>

          <div className="two-col">
            <section className="cyber-panel">
              <h3 className="panel-heading">
                <Activity size={18} color="#22d3ee" />
                Top SHAP Feature Contributions ({scan.predicted_class})
              </h3>
              {shapChartData.length === 0 ? (
                <p className="shap-meta">
                  SHAP explanation was disabled for this scan.
                </p>
              ) : (
                <div style={{ width: '100%', height: 260 }}>
                  <ResponsiveContainer>
                    <BarChart
                      data={shapChartData}
                      layout="vertical"
                      margin={{ top: 5, right: 20, left: 20, bottom: 5 }}
                    >
                      <XAxis type="number" stroke="#6e82a8" tick={{ fill: '#9fb0d0', fontSize: 11 }} />
                      <YAxis
                        type="category"
                        dataKey="feature"
                        width={145}
                        stroke="#6e82a8"
                        tick={{ fill: '#eef4ff', fontSize: 11, fontFamily: 'JetBrains Mono' }}
                      />
                      <Tooltip
                        contentStyle={{
                          background: '#060b18',
                          border: '1px solid #22d3ee',
                          borderRadius: 8,
                          color: '#eef4ff',
                        }}
                        formatter={(val) => [Number(val).toFixed(4), 'SHAP']}
                      />
                      <Bar dataKey="shap" radius={[0, 4, 4, 0]}>
                        {shapChartData.map((entry) => (
                          <Cell
                            key={entry.feature}
                            fill={entry.shap >= 0 ? '#ef4444' : '#10b981'}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </section>

            <section className="cyber-panel">
              <h3 className="panel-heading">Calibrated Class Probabilities</h3>
              {Object.entries(probabilities).map(([label, prob]) => {
                const pct = Math.max(0, Math.min(100, Number(prob) * 100));
                return (
                  <div className="prob-row" key={label}>
                    <div className="prob-header">
                      <span>{label}</span>
                      <span className="mono">{pct.toFixed(2)}%</span>
                    </div>
                    <div className="bar-track">
                      <motion.div
                        className="bar-fill"
                        initial={{ width: 0 }}
                        animate={{ width: `${pct}%` }}
                        transition={{ duration: 0.55 }}
                      />
                    </div>
                  </div>
                );
              })}
            </section>
          </div>
        </motion.div>
      )}
    </motion.div>
  );
}
