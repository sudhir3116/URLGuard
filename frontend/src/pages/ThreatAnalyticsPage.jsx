import { useMemo } from 'react';
import { useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import { BarChart3, PieChart as PieIcon } from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useScans } from '../context/ScanContext';

const VERDICT_COLORS = {
  benign: '#10b981',
  phishing: '#ef4444',
  malware: '#f97316',
  defacement: '#eab308',
  Uncertain: '#f59e0b',
};

export default function ThreatAnalyticsPage() {
  const { scans } = useScans();
  const navigate = useNavigate();

  const verdictData = useMemo(() => {
    const counts = {};
    for (const s of scans) {
      const v = s.verdict || s.predicted_class || 'Uncertain';
      counts[v] = (counts[v] || 0) + 1;
    }
    return Object.entries(counts).map(([name, value]) => ({
      name,
      value,
      color: VERDICT_COLORS[name] || '#22d3ee',
    }));
  }, [scans]);

  const riskLevelData = useMemo(() => {
    const order = ['Low', 'Moderate', 'High', 'Critical'];
    const map = { Low: 0, Moderate: 0, High: 0, Critical: 0 };
    for (const s of scans) {
      const lvl = s.risk_level || 'Low';
      if (lvl in map) map[lvl] += 1;
    }
    return order.map((level) => ({ level, count: map[level] }));
  }, [scans]);

  const trendData = useMemo(() => {
    return [...scans]
      .slice(0, 20)
      .reverse()
      .map((s, idx) => ({
        index: `#${s.id || idx + 1}`,
        risk: Number(s.risk_score || 0),
        confidence: Number((Number(s.confidence || 0) * 100).toFixed(1)),
      }));
  }, [scans]);

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.985 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.3 }}
    >
      <div className="module-header">
        <div>
          <div className="module-kicker">TELEMETRY ANALYTICS // MYSQL PERSISTED DATA</div>
          <h2 className="module-title">Threat Analytics</h2>
          <p className="module-subtitle">
            Aggregated verdict distributions, risk severity tiers, and confidence trends across your actual saved scans.
          </p>
        </div>
      </div>

      {scans.length === 0 ? (
        <section className="cyber-panel empty-state">
          <BarChart3 size={36} color="#22d3ee" />
          <p>No scan data available yet. Run URL scans from Command to populate analytics.</p>
          <button
            type="button"
            className="btn btn-primary"
            style={{ marginTop: '0.75rem' }}
            onClick={() => navigate('/dashboard')}
          >
            Go to Command Centre
          </button>
        </section>
      ) : (
        <>
          <div className="two-col" style={{ marginBottom: '1.35rem' }}>
            <section className="cyber-panel">
              <h3 className="panel-heading">
                <PieIcon size={18} color="#22d3ee" />
                Verdict Distribution ({scans.length} scans)
              </h3>
              <div style={{ width: '100%', height: 280 }}>
                <ResponsiveContainer>
                  <PieChart>
                    <Pie
                      data={verdictData}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      innerRadius={60}
                      outerRadius={95}
                      paddingAngle={3}
                    >
                      {verdictData.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip
                      contentStyle={{
                        background: '#060b18',
                        border: '1px solid #22d3ee',
                        borderRadius: 8,
                        color: '#eef4ff',
                      }}
                    />
                  </PieChart>
                </ResponsiveContainer>
              </div>
              <div style={{ display: 'flex', gap: '0.65rem', flexWrap: 'wrap', justifyContent: 'center' }}>
                {verdictData.map((d) => (
                  <span key={d.name} className="legend-pill" style={{ borderColor: d.color, color: d.color }}>
                    {d.name}: {d.value}
                  </span>
                ))}
              </div>
            </section>

            <section className="cyber-panel">
              <h3 className="panel-heading">
                <BarChart3 size={18} color="#22d3ee" />
                Risk Severity Breakdown
              </h3>
              <div style={{ width: '100%', height: 300 }}>
                <ResponsiveContainer>
                  <BarChart data={riskLevelData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(56,189,248,0.1)" />
                    <XAxis dataKey="level" stroke="#6e82a8" tick={{ fill: '#9fb0d0', fontSize: 12 }} />
                    <YAxis allowDecimals={false} stroke="#6e82a8" tick={{ fill: '#9fb0d0', fontSize: 12 }} />
                    <Tooltip
                      contentStyle={{
                        background: '#060b18',
                        border: '1px solid #22d3ee',
                        borderRadius: 8,
                        color: '#eef4ff',
                      }}
                    />
                    <Bar dataKey="count" fill="#3b82f6" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>

          <section className="cyber-panel">
            <h3 className="panel-heading">Recent Scan Risk vs. Calibrated Confidence (%)</h3>
            <div style={{ width: '100%', height: 270 }}>
              <ResponsiveContainer>
                <AreaChart data={trendData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(56,189,248,0.1)" />
                  <XAxis dataKey="index" stroke="#6e82a8" tick={{ fill: '#9fb0d0', fontSize: 11 }} />
                  <YAxis domain={[0, 100]} stroke="#6e82a8" tick={{ fill: '#9fb0d0', fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{
                      background: '#060b18',
                      border: '1px solid #22d3ee',
                      borderRadius: 8,
                      color: '#eef4ff',
                    }}
                  />
                  <Area type="monotone" dataKey="risk" name="Risk Indicator" stroke="#ef4444" fill="rgba(239,68,68,0.18)" />
                  <Area type="monotone" dataKey="confidence" name="Confidence %" stroke="#22d3ee" fill="rgba(34,211,238,0.16)" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </section>
        </>
      )}
    </motion.div>
  );
}
