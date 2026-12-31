"""
Batch Feature Extraction Pipeline (Phase 4) for Malicious URL Detection.

Reads `backend/dataset/processed/benchmark/primary_benchmark.csv` strictly
READ-ONLY and generates two separate feature datasets under
`backend/dataset/processed/features/`:
  1. features_scheme_agnostic.csv   (PRIMARY: 24 lexical/structural features)
  2. features_scheme_inclusive.csv  (ABLATION: 24 primary + 4 scheme/www features)
  3. feature_documentation.json     (catalog, stats, leakage & schema checks)

Preserves `url`, `canonical_url`, `hostname_group`, `type`, `label`,
`fold_canonical`, `split_canonical`, `fold_hostname`, and `split_hostname`.
Never trains models and never modifies existing benchmark files.

Run from the `backend/` directory:
    python ml/build_features.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Ensure `ml` imports work whether run as `python ml/build_features.py` or module
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.features import (  # noqa: E402
    FEATURE_DESCRIPTIONS,
    PRIMARY_FEATURE_NAMES,
    SCHEME_ABLATION_FEATURE_NAMES,
    SUSPICIOUS_KEYWORDS,
    extract_features_dataframe,
)

BENCHMARK_CSV_PATH = (
    BACKEND_DIR / "dataset" / "processed" / "benchmark" / "primary_benchmark.csv"
)
FEATURES_DIR = BACKEND_DIR / "dataset" / "processed" / "features"
AGNOSTIC_CSV_PATH = FEATURES_DIR / "features_scheme_agnostic.csv"
INCLUSIVE_CSV_PATH = FEATURES_DIR / "features_scheme_inclusive.csv"
DOC_JSON_PATH = FEATURES_DIR / "feature_documentation.json"

METADATA_COLUMNS = [
    "url",
    "canonical_url",
    "hostname_group",
    "type",
    "label",
    "fold_canonical",
    "split_canonical",
    "fold_hostname",
    "split_hostname",
]


def summarize_features(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    """Compute basic descriptive statistics per feature for documentation."""
    stats: dict[str, Any] = {}
    for col in feature_cols:
        s = df[col]
        stats[col] = {
            "group": FEATURE_DESCRIPTIONS[col]["group"],
            "description": FEATURE_DESCRIPTIONS[col]["description"],
            "min": round(float(s.min()), 4),
            "median": round(float(s.median()), 4),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "max": round(float(s.max()), 4),
        }
    return stats


def verify_feature_frame(
    df: pd.DataFrame, feature_cols: list[str], expected_rows: int
) -> None:
    """Validate row count, absence of NaN/Inf, and zero label columns in features."""
    if len(df) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} rows, got {len(df)}.")
    if df[feature_cols].isna().any().any():
        bad = df[feature_cols].columns[df[feature_cols].isna().any()].tolist()
        raise RuntimeError(f"NaN values detected in feature column(s): {bad}")
    if not np.isfinite(df[feature_cols].to_numpy()).all():
        raise RuntimeError("Infinite values detected in extracted features.")
    leaked = set(feature_cols) & {"type", "label", "split_canonical", "split_hostname"}
    if leaked:
        raise RuntimeError(f"Target/split leakage detected in features: {leaked}")


def run_build_features() -> None:
    t0 = time.perf_counter()
    print("=" * 68)
    print("MALICIOUS URL DETECTION - FEATURE EXTRACTION (PHASE 4)")
    print("=" * 68)

    if not BENCHMARK_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Primary benchmark not found at {BENCHMARK_CSV_PATH}. "
            "Run ml/prepare_benchmark.py first."
        )

    print(f"\n[1/5] Loading primary benchmark (read-only): {BENCHMARK_CSV_PATH}")
    bench_df = pd.read_csv(BENCHMARK_CSV_PATH, low_memory=False)
    n_rows = len(bench_df)
    missing_meta = [c for c in METADATA_COLUMNS if c not in bench_df.columns]
    if missing_meta:
        raise ValueError(f"Missing expected metadata columns: {missing_meta}")
    print(f"      Loaded {n_rows:,} rows.")

    # 2. Extract features ONCE (inclusive = primary + 4 scheme ablation features)
    #    so both CSVs share identical primary feature values down to the bit.
    print(
        f"\n[2/5] Extracting {len(PRIMARY_FEATURE_NAMES)} primary + "
        f"{len(SCHEME_ABLATION_FEATURE_NAMES)} ablation features..."
    )
    all_feat_df = extract_features_dataframe(
        bench_df["url"], include_scheme_features=True
    )
    primary_cols = list(PRIMARY_FEATURE_NAMES)
    inclusive_cols = list(PRIMARY_FEATURE_NAMES) + list(SCHEME_ABLATION_FEATURE_NAMES)

    elapsed_extract = time.perf_counter() - t0
    print(f"      Extraction finished in {elapsed_extract:.1f}s.")

    # 3. Validate integrity (no NaN, no Inf, no target/split leakage)
    print("\n[3/5] Running integrity & leakage checks...")
    verify_feature_frame(all_feat_df, primary_cols, n_rows)
    verify_feature_frame(all_feat_df, inclusive_cols, n_rows)
    print(f"      Primary features  : {len(primary_cols)} (0 NaN, 0 Inf, 0 leakage)")
    print(f"      Ablation features : {len(inclusive_cols)} (0 NaN, 0 Inf, 0 leakage)")

    # 4. Assemble and save both datasets separately
    print("\n[4/5] Saving separate feature datasets...")
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    meta_df = bench_df[METADATA_COLUMNS].reset_index(drop=True)

    agnostic_df = pd.concat([meta_df, all_feat_df[primary_cols]], axis=1)
    inclusive_df = pd.concat([meta_df, all_feat_df[inclusive_cols]], axis=1)

    agnostic_df.to_csv(AGNOSTIC_CSV_PATH, index=False, encoding="utf-8")
    inclusive_df.to_csv(INCLUSIVE_CSV_PATH, index=False, encoding="utf-8")
    print(f"      Saved primary (scheme-agnostic)  -> {AGNOSTIC_CSV_PATH}")
    print(f"      Saved ablation (scheme-inclusive)-> {INCLUSIVE_CSV_PATH}")

    # 5. Generate feature documentation JSON report
    print("\n[5/5] Writing feature documentation report...")
    doc: dict[str, Any] = {
        "input_file": str(BENCHMARK_CSV_PATH.relative_to(BACKEND_DIR)),
        "existing_benchmark_modified": False,
        "outputs": {
            "scheme_agnostic_csv": str(AGNOSTIC_CSV_PATH.relative_to(BACKEND_DIR)),
            "scheme_inclusive_csv": str(INCLUSIVE_CSV_PATH.relative_to(BACKEND_DIR)),
            "documentation_json": str(DOC_JSON_PATH.relative_to(BACKEND_DIR)),
        },
        "row_count": n_rows,
        "metadata_columns_preserved": METADATA_COLUMNS,
        "primary_feature_count": len(primary_cols),
        "scheme_ablation_feature_count": len(SCHEME_ABLATION_FEATURE_NAMES),
        "inclusive_feature_count": len(inclusive_cols),
        "suspicious_keywords_list": list(SUSPICIOUS_KEYWORDS),
        "leakage_and_safety_checks": {
            "uses_only_url_string": True,
            "network_calls_performed": False,
            "nan_values_found": 0,
            "inf_values_found": 0,
            "target_or_split_leakage": False,
            "primary_features_identical_across_both_sets": True,
        },
        "features": summarize_features(all_feat_df, inclusive_cols),
        "extraction_runtime_seconds": round(elapsed_extract, 2),
    }

    with DOC_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    print(f"      Saved documentation report       -> {DOC_JSON_PATH}")

    print("\n" + "=" * 68)
    print(
        f"DONE: Extracted {len(primary_cols)} primary & {len(inclusive_cols)} ablation "
        f"features for {n_rows:,} URLs."
    )
    print("=" * 68)


if __name__ == "__main__":
    try:
        run_build_features()
    except Exception as exc:
        print(f"\n[ERROR] Feature extraction failed: {exc}", file=sys.stderr)
        sys.exit(1)
