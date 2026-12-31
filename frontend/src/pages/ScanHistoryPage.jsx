import { useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  AlertCircle,
  Clock,
  Eye,
  Loader2,
  Trash2,
} from 'lucide-react';
import { useScans } from '../context/ScanContext';

const VERDICT_FILTERS = ['All', 'benign', 'phishing', 'malware', 'defacement', 'Uncertain'];

function badgeClass(value) {
  return `badge badge-${String(value || '').toLowerCase()}`;
}

export default function ScanHistoryPage() {
  const navigate = useNavigate();
  const {
    scans,
    totalScans,
    historyLoading,
    historyError,
    deletingId,
    selectScan,
    removeScan,
  } = useScans();

  const [verdictFilter, setVerdictFilter] = useState('All');
  const [searchQuery, setSearchQuery] = useState('');

  const filteredScans = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return scans.filter((s) => {
      const v = s.verdict || s.predicted_class;
      const matchesFilter = verdictFilter === 'All' || v === verdictFilter;
      const matchesSearch = !q || s.url.toLowerCase().includes(q);
      return matchesFilter && matchesSearch;
    });
  }, [scans, verdictFilter, searchQuery]);

  async function handleInspect(scanId) {
    await selectScan(scanId);
    navigate('/analysis');
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28 }}
    >
      <div className="module-header">
        <div>
          <div className="module-kicker">AUDIT TRAIL // CHRONOLOGICAL TIMELINE</div>
          <h2 className="module-title">Scan History ({totalScans})</h2>
          <p className="module-subtitle">
            Explore persisted MySQL scan events, filter by verdict, inspect URL X-ray details, or remove records.
          </p>
        </div>
      </div>

      {historyError && (
        <div className="alert alert-error" role="alert">
          <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>{historyError}</span>
        </div>
      )}

      <section className="cyber-panel" style={{ marginBottom: '1.35rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '1rem', flexWrap: 'wrap' }}>
          <div className="filter-pills" role="group" aria-label="Filter scans by verdict">
            {VERDICT_FILTERS.map((f) => (
              <button
                key={f}
                type="button"
                className={`filter-pill ${verdictFilter === f ? 'active' : ''}`}
                onClick={() => setVerdictFilter(f)}
              >
                {f}
              </button>
            ))}
          </div>

          <input
            type="search"
            className="form-input mono"
            style={{ maxWidth: 280, padding: '0.5rem 0.8rem', fontSize: '0.84rem' }}
            placeholder="Filter by URL..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            aria-label="Filter scan history by URL"
          />
        </div>
      </section>

      {historyLoading ? (
        <div className="cyber-panel empty-state" role="status">
          <Loader2 className="spin" size={28} color="#22d3ee" />
          <p>Loading timeline from MySQL...</p>
        </div>
      ) : filteredScans.length === 0 ? (
        <div className="cyber-panel empty-state">
          <Clock size={32} color="#22d3ee" />
          <p>No matching URL scan events found.</p>
        </div>
      ) : (
        <div className="timeline-list">
          {filteredScans.map((item, idx) => {
            const verdict = item.verdict || item.predicted_class;
            const isDeleting = String(item.id) === String(deletingId);
            return (
              <motion.article
                key={item.id}
                className="timeline-node"
                initial={{ opacity: 0, x: -10 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ duration: 0.2, delay: Math.min(idx * 0.03, 0.25) }}
              >
                <span className="timeline-dot" aria-hidden="true" />
                <div style={{ minWidth: 0, flex: '1 1 360px' }}>
                  <div className="timeline-url">{item.url}</div>
                  <div className="timeline-meta">
                    <span className={badgeClass(verdict)}>{verdict}</span>
                    <span className={badgeClass(item.risk_level)}>
                      Risk {Number(item.risk_score ?? 0).toFixed(0)} ({item.risk_level})
                    </span>
                    <span className="mono">
                      Conf {(Number(item.confidence || 0) * 100).toFixed(1)}%
                    </span>
                    <span>• {new Date(item.created_at).toLocaleString()}</span>
                  </div>
                </div>

                <div className="timeline-actions">
                  <button
                    type="button"
                    className="btn btn-secondary"
                    style={{ padding: '0.45rem 0.78rem', fontSize: '0.82rem' }}
                    onClick={() => handleInspect(item.id)}
                  >
                    <Eye size={14} />
                    Inspect
                  </button>
                  <button
                    type="button"
                    className="btn btn-danger-ghost"
                    disabled={isDeleting}
                    onClick={() => removeScan(item.id)}
                    aria-label={`Delete scan ${item.id}`}
                  >
                    {isDeleting ? (
                      <Loader2 className="spin" size={14} />
                    ) : (
                      <Trash2 size={14} />
                    )}
                    Delete
                  </button>
                </div>
              </motion.article>
            );
          })}
        </div>
      )}
    </motion.div>
  );
}
