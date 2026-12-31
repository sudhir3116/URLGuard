// Verified Phase 9 metrics from backend/models/phase9/reliability_report.json
// and backend/models/phase9/example_com_investigation.json

export const CALIBRATION_COMPARISON = [
  {
    model: 'Uncalibrated RF',
    accuracy: 0.8517,
    macroF1: 0.777,
    brierScore: 0.2178,
    logLoss: 0.4095,
    ece: 0.0462,
  },
  {
    model: 'Sigmoid (Platt)',
    accuracy: 0.8683,
    macroF1: 0.7815,
    brierScore: 0.2000,
    logLoss: 0.3835,
    ece: 0.0221,
  },
  {
    model: 'Isotonic (Active)',
    accuracy: 0.8706,
    macroF1: 0.7785,
    brierScore: 0.1971,
    logLoss: 0.3712,
    ece: 0.0172,
  },
];

export const RELIABILITY_DIAGRAM_DATA = [
  { bin: '0.35', perfect: 0.35, uncalibrated: 0.3988, isotonic: 0.416 },
  { bin: '0.45', perfect: 0.45, uncalibrated: 0.4746, isotonic: 0.5219 },
  { bin: '0.55', perfect: 0.55, uncalibrated: 0.5817, isotonic: 0.5675 },
  { bin: '0.65', perfect: 0.65, uncalibrated: 0.7469, isotonic: 0.7058 },
  { bin: '0.75', perfect: 0.75, uncalibrated: 0.8307, isotonic: 0.7893 },
  { bin: '0.85', perfect: 0.85, uncalibrated: 0.9304, isotonic: 0.883 },
  { bin: '0.95', perfect: 0.95, uncalibrated: 0.9804, isotonic: 0.9654 },
];

export const COVERAGE_VS_F1_DATA = [
  { threshold: '0.50', coverage: 97.61, macroF1: 79.39, maliciousF1: 77.37, accuracy: 87.95 },
  { threshold: '0.55', coverage: 93.58, macroF1: 80.85, maliciousF1: 79.34, accuracy: 89.45 },
  { threshold: '0.60', coverage: 89.74, macroF1: 82.24, maliciousF1: 81.08, accuracy: 90.68 },
  { threshold: '0.65', coverage: 85.26, macroF1: 83.92, maliciousF1: 83.19, accuracy: 91.9 },
  { threshold: '0.70', coverage: 79.45, macroF1: 85.82, maliciousF1: 85.67, accuracy: 93.29 },
  { threshold: '0.75*', coverage: 75.56, macroF1: 87.37, maliciousF1: 87.39, accuracy: 94.19 },
  { threshold: '0.80', coverage: 71.05, macroF1: 89.04, maliciousF1: 89.21, accuracy: 94.98 },
  { threshold: '0.85', coverage: 65.34, macroF1: 90.24, maliciousF1: 90.73, accuracy: 95.7 },
  { threshold: '0.90', coverage: 57.65, macroF1: 92.0, maliciousF1: 92.6, accuracy: 96.54 },
];

export const CROSS_DATASET_SUMMARY = [
  {
    benchmark: 'Canonical Split (n=126,544)',
    macroF1: 0.8736,
    maliciousF1: 0.8548,
    accuracy: 0.8964,
    fpr: 0.0793,
  },
  {
    benchmark: 'Unseen Hostname (n=128,214)',
    macroF1: 0.793,
    maliciousF1: 0.7615,
    accuracy: 0.8457,
    fpr: 0.1056,
  },
  {
    benchmark: 'External PhiUSIIL (n=235,370)',
    macroF1: 0.1937,
    maliciousF1: 0.3874,
    accuracy: 0.2402,
    fpr: 1.0,
  },
];

export const EXAMPLE_COM_CASE_STUDY = {
  url: 'https://example.com',
  uncalibratedClass: 'phishing',
  uncalibratedConfidence: 0.7928,
  top3Shap: [
    { feature: 'path_length', value: 0, shap: 0.1787 },
    { feature: 'slash_count', value: 0, shap: 0.1368 },
    { feature: 'url_length', value: 11, shap: 0.041 },
  ],
  rootOnlyCorpusStats: {
    total: 23026,
    phishingPct: 94.5,
    malwarePct: 4.3,
    benignPct: 1.2,
  },
};
