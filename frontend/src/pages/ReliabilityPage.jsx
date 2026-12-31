import { motion } from 'framer-motion';
import { Activity, AlertTriangle, CheckCircle2, Globe } from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  CALIBRATION_COMPARISON,
  COVERAGE_VS_F1_DATA,
  CROSS_DATASET_SUMMARY,
  EXAMPLE_COM_CASE_STUDY,
  RELIABILITY_DIAGRAM_DATA,
} from '../data/reliabilityMetrics';

export default function ReliabilityPage() {
  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
    >
      <div className="module-header">
        <div>
          <div className="module-kicker">MODEL VALIDATION // PHASE 9 VERIFIED METRICS</div>
          <h2 className="module-title">Calibration, Uncertainty &amp; Generalization</h2>
          <p className="module-subtitle">
            Hostname-grouped isotonic probability calibration, selective abstention coverage-vs-F1, and UCI PhiUSIIL cross-dataset audit.
          </p>
        </div>
      </div>

      <section className="kpi-strip">
        <div className="kpi-tile">
          <div className="kpi-label">ECE Reduction (Isotonic)</div>
          <div className="kpi-value" style={{ color: '#6ee7b7' }}>0.0462 → 0.0172</div>
          <div className="kpi-sub">62.8% calibration error reduction</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Default Abstention Gate</div>
          <div className="kpi-value" style={{ color: 'var(--cyan)' }}>75%</div>
          <div className="kpi-sub">75.56% coverage • 0.8737 selective macro-F1</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Unseen-Hostname Macro-F1</div>
          <div className="kpi-value">0.7930</div>
          <div className="kpi-sub">vs 0.8736 on random canonical split</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">PhiUSIIL External F1</div>
          <div className="kpi-value" style={{ color: '#fca5a5' }}>0.3874</div>
          <div className="kpi-sub">n=235,370 • root-domain shift exposed</div>
        </div>
      </section>

      <div className="two-col" style={{ marginBottom: '1.35rem' }}>
        <section className="cyber-panel">
          <h3 className="panel-heading">
            <CheckCircle2 size={18} color="#22d3ee" />
            Reliability Diagram (Confidence vs. Empirical Accuracy)
          </h3>
          <div style={{ width: '100%', height: 280 }}>
            <ResponsiveContainer>
              <LineChart data={RELIABILITY_DIAGRAM_DATA}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(56,189,248,0.1)" />
                <XAxis dataKey="bin" stroke="#6e82a8" tick={{ fill: '#9fb0d0', fontSize: 11 }} />
                <YAxis domain={[0.3, 1.0]} stroke="#6e82a8" tick={{ fill: '#9fb0d0', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    background: '#060b18',
                    border: '1px solid #22d3ee',
                    borderRadius: 8,
                    color: '#eef4ff',
                  }}
                />
                <Legend />
                <Line type="monotone" dataKey="perfect" name="Perfect Calibration" stroke="#6e82a8" strokeDasharray="4 4" dot={false} />
                <Line type="monotone" dataKey="uncalibrated" name="Uncalibrated RF" stroke="#f59e0b" strokeWidth={2} />
                <Line type="monotone" dataKey="isotonic" name="Isotonic Calibrated" stroke="#22d3ee" strokeWidth={2.5} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="cyber-panel">
          <h3 className="panel-heading">
            <Activity size={18} color="#22d3ee" />
            Coverage vs. Selective F1 (Uncertain Threshold Sweep)
          </h3>
          <div style={{ width: '100%', height: 280 }}>
            <ResponsiveContainer>
              <LineChart data={COVERAGE_VS_F1_DATA}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(56,189,248,0.1)" />
                <XAxis dataKey="threshold" stroke="#6e82a8" tick={{ fill: '#9fb0d0', fontSize: 11 }} />
                <YAxis domain={[50, 100]} stroke="#6e82a8" tick={{ fill: '#9fb0d0', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    background: '#060b18',
                    border: '1px solid #22d3ee',
                    borderRadius: 8,
                    color: '#eef4ff',
                  }}
                />
                <Legend />
                <Line type="monotone" dataKey="coverage" name="Coverage %" stroke="#8b5cf6" strokeWidth={2} />
                <Line type="monotone" dataKey="macroF1" name="Selective Macro-F1 %" stroke="#22d3ee" strokeWidth={2.5} />
                <Line type="monotone" dataKey="maliciousF1" name="Selective Malicious-F1 %" stroke="#10b981" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      <div className="two-col">
        <section className="cyber-panel">
          <h3 className="panel-heading">
            <Globe size={18} color="#22d3ee" />
            Internal vs. Cross-Dataset Generalization
          </h3>
          <div style={{ overflowX: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Benchmark</th>
                  <th>Accuracy</th>
                  <th>Macro-F1</th>
                  <th>Malicious-F1</th>
                  <th>FPR</th>
                </tr>
              </thead>
              <tbody>
                {CROSS_DATASET_SUMMARY.map((row) => (
                  <tr key={row.benchmark}>
                    <td>{row.benchmark}</td>
                    <td className="mono">{row.accuracy.toFixed(4)}</td>
                    <td className="mono">{row.macroF1.toFixed(4)}</td>
                    <td className="mono">{row.maliciousF1.toFixed(4)}</td>
                    <td className="mono">{row.fpr.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <h4 style={{ marginTop: '1.25rem', marginBottom: '0.6rem', fontSize: '0.92rem' }}>
            Calibration Method Comparison (`internal_test`, n=73,076)
          </h4>
          <div style={{ overflowX: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Method</th>
                  <th>Brier Score</th>
                  <th>Log Loss</th>
                  <th>ECE</th>
                </tr>
              </thead>
              <tbody>
                {CALIBRATION_COMPARISON.map((row) => (
                  <tr key={row.model}>
                    <td>{row.model}</td>
                    <td className="mono">{row.brierScore.toFixed(4)}</td>
                    <td className="mono">{row.logLoss.toFixed(4)}</td>
                    <td className="mono">{row.ece.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="cyber-panel">
          <h3 className="panel-heading">
            <AlertTriangle size={18} color="#f59e0b" />
            False-Positive Case Study: <code>{EXAMPLE_COM_CASE_STUDY.url}</code>
          </h3>
          <p className="module-subtitle" style={{ marginBottom: '1rem' }}>
            Uncalibrated baseline predicted{' '}
            <strong>{EXAMPLE_COM_CASE_STUDY.uncalibratedClass}</strong> (
            {(EXAMPLE_COM_CASE_STUDY.uncalibratedConfidence * 100).toFixed(2)}% confidence).
            Top 3 SHAP contributors:
          </p>
          {EXAMPLE_COM_CASE_STUDY.top3Shap.map((item) => (
            <div className="shap-item" key={item.feature}>
              <div>
                <div className="shap-feature">{item.feature}</div>
                <div className="shap-meta">feature value = {item.value}</div>
              </div>
              <span className="shap-positive">+{item.shap.toFixed(4)}</span>
            </div>
          ))}
          <div className="alert alert-warning" style={{ marginTop: '1rem', marginBottom: 0 }}>
            <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
            <span>
              In the training corpus, {EXAMPLE_COM_CASE_STUDY.rootOnlyCorpusStats.total.toLocaleString()} root-only URLs (<code>path_length=0</code>, <code>slash_count=0</code>) are{' '}
              <strong>{EXAMPLE_COM_CASE_STUDY.rootOnlyCorpusStats.phishingPct}% phishing</strong> and only{' '}
              <strong>{EXAMPLE_COM_CASE_STUDY.rootOnlyCorpusStats.benignPct}% benign</strong>. This explains both the <code>example.com</code> false positive and the 100% FPR on PhiUSIIL root homepages.
            </span>
          </div>
        </section>
      </div>
    </motion.div>
  );
}
