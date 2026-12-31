import { useState } from 'react';
import { motion } from 'framer-motion';
import { ScanSearch } from 'lucide-react';

function riskClass(riskIndicator) {
  if (riskIndicator === 'suspicious') return 'xray-suspicious';
  if (riskIndicator === 'protective') return 'xray-protective';
  return 'xray-neutral';
}

export default function UrlXray({
  urlComponents = [],
  globalFeatures = [],
  explainedClass = '',
  fallbackUrl = '',
}) {
  const [activeIndex, setActiveIndex] = useState(null);

  if (!urlComponents.length && !fallbackUrl) {
    return null;
  }

  return (
    <div className="xray-wrapper">
      <div className="xray-header">
        <h3>
          <ScanSearch
            size={16}
            style={{ verticalAlign: 'text-bottom', marginRight: 6 }}
          />
          URL X-ray — Component-Level SHAP Attribution
        </h3>
        <div className="xray-legend">
          <span className="legend-pill legend-suspicious">Suspicious</span>
          <span className="legend-pill legend-protective">Protective</span>
          <span className="legend-pill legend-neutral">Neutral / Unmapped</span>
        </div>
      </div>

      <div className="xray-bar" role="region" aria-label="Interactive URL X-ray breakdown">
        {urlComponents.length > 0 ? (
          urlComponents.map((comp, idx) => {
            const isOpen = activeIndex === idx;
            const features = comp.contributing_features || [];
            const tooltipId = `xray-tooltip-${idx}`;

            return (
              <motion.span
                key={`${comp.type}-${idx}`}
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.2, delay: idx * 0.04 }}
                className={`xray-segment ${riskClass(comp.risk_indicator)}`}
                tabIndex={0}
                aria-describedby={isOpen ? tooltipId : undefined}
                onMouseEnter={() => setActiveIndex(idx)}
                onMouseLeave={() => setActiveIndex(null)}
                onFocus={() => setActiveIndex(idx)}
                onBlur={() => setActiveIndex(null)}
              >
                <span className="xray-segment-text">{comp.value}</span>
                <span className="xray-segment-tag">{comp.type}</span>

                {isOpen && (
                  <div
                    id={tooltipId}
                    role="tooltip"
                    className="xray-tooltip"
                  >
                    <div className="xray-tooltip-head">
                      <span className="xray-tooltip-type">{comp.type}</span>
                      <span className={`badge badge-${comp.risk_indicator === 'suspicious' ? 'phishing' : comp.risk_indicator === 'protective' ? 'benign' : 'low'}`}>
                        {comp.risk_indicator}
                      </span>
                    </div>
                    <div className="xray-tooltip-val">{comp.value}</div>

                    {features.length === 0 ? (
                      <p className="shap-meta" style={{ margin: '0.4rem 0 0' }}>
                        No model features mapped to this component.
                      </p>
                    ) : (
                      <>
                        <div className="shap-meta" style={{ marginBottom: '0.35rem' }}>
                          Aggregated SHAP ({explainedClass || 'predicted class'}):{' '}
                          <strong>
                            {Number(comp.total_shap) >= 0 ? '+' : ''}
                            {Number(comp.total_shap).toFixed(4)}
                          </strong>
                        </div>
                        <div className="xray-tooltip-features">
                          {features.map((f) => {
                            const sv = Number(f.shap_value || 0);
                            return (
                              <div className="xray-tooltip-row" key={f.feature}>
                                <div>
                                  <code>{f.feature}</code> = {String(f.value)}
                                  <div className="shap-meta">
                                    {f.effect === 'increases_probability'
                                      ? `Increases P(${explainedClass || 'class'})`
                                      : `Decreases P(${explainedClass || 'class'})`}
                                  </div>
                                </div>
                                <span
                                  className={
                                    sv >= 0 ? 'shap-positive' : 'shap-negative'
                                  }
                                >
                                  {sv >= 0 ? '+' : ''}
                                  {sv.toFixed(4)}
                                </span>
                              </div>
                            );
                          })}
                        </div>
                      </>
                    )}
                  </div>
                )}
              </motion.span>
            );
          })
        ) : (
          <span className="xray-segment xray-neutral">{fallbackUrl}</span>
        )}
      </div>

      {globalFeatures.length > 0 && (
        <div className="sub-card" style={{ marginTop: '1rem' }}>
          <h3>Global &amp; Unmapped SHAP Features (Whole-URL Context)</h3>
          <p className="shap-meta" style={{ marginTop: '-0.35rem', marginBottom: '0.75rem' }}>
            Whole-URL lexical metrics (such as length, entropy, and character counts) are
            evaluated globally and are not attributed to a single URL component.
          </p>
          <div className="global-shap-grid">
            {globalFeatures.slice(0, 8).map((item) => {
              const sv = Number(item.shap_value || 0);
              return (
                <div className="shap-item" key={item.feature}>
                  <div>
                    <div className="shap-feature">{item.feature}</div>
                    <div className="shap-meta">
                      value: {String(item.value)} • {item.effect}
                    </div>
                  </div>
                  <div className={sv >= 0 ? 'shap-positive' : 'shap-negative'}>
                    {sv >= 0 ? '+' : ''}
                    {sv.toFixed(4)}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
