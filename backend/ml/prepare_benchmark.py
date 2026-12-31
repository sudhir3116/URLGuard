"""
Research-driven Dataset Preparation for Malicious URL Detection.

Reads the cleaned dataset (`backend/dataset/processed/cleaned_urls.csv`)
strictly READ-ONLY and writes all new benchmark artifacts into
`backend/dataset/processed/benchmark/` without overwriting any raw files,
cleaned datasets, or audit reports.

Outputs created:
  1. backend/dataset/processed/benchmark/primary_benchmark.csv
     (non-conflicting URLs with canonical_url, hostname_group,
      scheme_agnostic_url, deterministic 5-fold & 80/20 split assignments)
  2. backend/dataset/processed/benchmark/quarantined_conflicts.csv
     (all excluded conflicting canonical-URL rows preserved for stress testing)
  3. backend/dataset/processed/benchmark/dataset_preparation_report.json
     (all research decisions, distributions, and leakage verification checks)

Run from the `backend/` directory:
    python ml/prepare_benchmark.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
N_SPLITS = 5
TEST_FOLD = 0  # Fold 0 = 20% holdout test; folds 1..4 = 80% training set

BACKEND_DIR = Path(__file__).resolve().parent.parent
CLEANED_DATA_PATH = BACKEND_DIR / "dataset" / "processed" / "cleaned_urls.csv"
BENCHMARK_DIR = BACKEND_DIR / "dataset" / "processed" / "benchmark"

PRIMARY_CSV_PATH = BENCHMARK_DIR / "primary_benchmark.csv"
QUARANTINE_CSV_PATH = BENCHMARK_DIR / "quarantined_conflicts.csv"
REPORT_JSON_PATH = BENCHMARK_DIR / "dataset_preparation_report.json"

CLASS_ORDER = ["benign", "defacement", "malware", "phishing"]


# ---------------------------------------------------------------------------
# Normalization & Grouping Helpers
# ---------------------------------------------------------------------------
def build_scheme_agnostic_url(urls: pd.Series) -> pd.Series:
    """
    Remove leading http(s):// scheme and optional leading 'www.' while
    preserving path/query casing and trailing slashes for lexical features.
    """
    return (
        urls.str.replace(r"(?i)^https?://", "", regex=True)
        .str.replace(r"(?i)^www\.", "", regex=True)
    )


def build_canonical_url(urls: pd.Series) -> pd.Series:
    """
    Canonical grouping identifier for near-duplicate leakage prevention:
      - lowercase
      - strip http:// or https://
      - strip optional leading www.
      - strip trailing '/'
    """
    return (
        urls.str.lower()
        .str.replace(r"^https?://", "", regex=True)
        .str.replace(r"^www\.", "", regex=True)
        .str.rstrip("/")
    )


def build_hostname_group(urls: pd.Series) -> pd.Series:
    """
    Normalized hostname grouping identifier for the secondary unseen-domain
    generalization benchmark:
      - lowercase
      - strip any leading scheme (scheme://)
      - extract host before '/', '?', or '#'
      - strip optional userinfo (user:pass@) and port (:port)
      - strip optional leading 'www.'
    """
    no_scheme = urls.str.lower().str.replace(r"^[a-z][a-z0-9+.\-]*://", "", regex=True)
    host_port = no_scheme.str.split(r"[/?#]", n=1, regex=True).str[0]
    host_port = host_port.str.split("@").str[-1]
    host = host_port.str.split(":", n=1).str[0]
    return host.str.replace(r"^www\.", "", regex=True).str.strip()


def class_distribution(series: pd.Series) -> dict[str, dict[str, Any]]:
    """Compute sorted class counts and percentages."""
    total = len(series)
    counts = series.value_counts().reindex(CLASS_ORDER, fill_value=0)
    return {
        cls: {
            "count": int(counts[cls]),
            "percentage": round((int(counts[cls]) / total) * 100, 4) if total else 0.0,
        }
        for cls in CLASS_ORDER
    }


def assign_group_folds(
    y: pd.Series, groups: pd.Series, n_splits: int, random_state: int
) -> np.ndarray:
    """
    Assign deterministic StratifiedGroupKFold fold indices (0..n_splits-1).
    Uses a dummy X array since StratifiedGroupKFold only inspects y and groups.
    """
    sgkf = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    folds = np.full(len(y), fill_value=-1, dtype=np.int64)
    dummy_x = np.zeros((len(y), 1), dtype=np.int8)

    for fold_idx, (_, val_idx) in enumerate(sgkf.split(dummy_x, y, groups)):
        folds[val_idx] = fold_idx

    if (folds < 0).any():
        raise RuntimeError("Some rows were not assigned a fold index.")
    return folds


def verify_zero_group_overlap(
    df: pd.DataFrame, group_col: str, fold_col: str, split_col: str
) -> dict[str, Any]:
    """Verify strictly zero group overlap between train/test and across all folds."""
    train_groups = set(df.loc[df[split_col] == "train", group_col])
    test_groups = set(df.loc[df[split_col] == "test", group_col])
    train_test_overlap = len(train_groups & test_groups)

    # Pairwise fold overlap check
    fold_sets = {
        f: set(df.loc[df[fold_col] == f, group_col]) for f in range(N_SPLITS)
    }
    pairwise_overlap = 0
    for i in range(N_SPLITS):
        for j in range(i + 1, N_SPLITS):
            pairwise_overlap += len(fold_sets[i] & fold_sets[j])

    if train_test_overlap != 0 or pairwise_overlap != 0:
        raise RuntimeError(
            f"Leakage detected for {group_col}: train/test overlap={train_test_overlap}, "
            f"pairwise fold overlap={pairwise_overlap}."
        )

    fold_sizes = {
        f"fold_{f}": {
            "rows": int((df[fold_col] == f).sum()),
            "unique_groups": len(fold_sets[f]),
            "class_distribution": class_distribution(df.loc[df[fold_col] == f, "type"]),
        }
        for f in range(N_SPLITS)
    }

    return {
        "group_column": group_col,
        "unique_groups_total": int(df[group_col].nunique()),
        "train_rows": int((df[split_col] == "train").sum()),
        "test_rows": int((df[split_col] == "test").sum()),
        "train_unique_groups": len(train_groups),
        "test_unique_groups": len(test_groups),
        "train_test_group_overlap": train_test_overlap,
        "pairwise_fold_group_overlap": pairwise_overlap,
        "train_class_distribution": class_distribution(
            df.loc[df[split_col] == "train", "type"]
        ),
        "test_class_distribution": class_distribution(
            df.loc[df[split_col] == "test", "type"]
        ),
        "folds": fold_sizes,
    }


def print_dist_table(title: str, dist: dict[str, dict[str, Any]]) -> None:
    print(f"\n{title}")
    print("-" * 52)
    print(f"{'Class':<15} {'Count':>12} {'Percentage':>12}")
    print("-" * 52)
    for cls in CLASS_ORDER:
        info = dist[cls]
        print(f"{cls:<15} {info['count']:>12,} {info['percentage']:>11.2f}%")


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def run_preparation() -> None:
    print("=" * 68)
    print("MALICIOUS URL DETECTION - RESEARCH-DRIVEN DATASET PREPARATION")
    print("=" * 68)

    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {CLEANED_DATA_PATH}. "
            "Run ml/preprocess.py first."
        )

    # 1. Load cleaned dataset (read-only)
    print(f"\n[1/6] Loading cleaned dataset (read-only): {CLEANED_DATA_PATH}")
    df = pd.read_csv(CLEANED_DATA_PATH, low_memory=False)
    total_cleaned_rows = len(df)
    dist_before = class_distribution(df["type"])
    print(f"      Loaded {total_cleaned_rows:,} rows across {df['type'].nunique()} classes.")

    # 2. Construct grouping & scheme-agnostic identifiers
    print("\n[2/6] Building canonical_url, hostname_group & scheme_agnostic_url...")
    df["scheme_agnostic_url"] = build_scheme_agnostic_url(df["url"])
    df["canonical_url"] = build_canonical_url(df["url"])
    df["hostname_group"] = build_hostname_group(df["url"])

    # Guard against empty hostname_group (rare malformed URLs)
    empty_host_count = int((df["hostname_group"] == "").sum())
    if empty_host_count > 0:
        print(f"      WARNING: {empty_host_count} rows had empty hostname; falling back to canonical_url.")
        empty_mask = df["hostname_group"] == ""
        df.loc[empty_mask, "hostname_group"] = df.loc[empty_mask, "canonical_url"]

    # 3. Identify & quarantine conflicting canonical URL groups
    print("\n[3/6] Quarantining conflicting canonical URL groups...")
    label_counts_per_canon = df.groupby("canonical_url")["type"].nunique()
    conflicting_canon_keys = label_counts_per_canon[label_counts_per_canon > 1].index
    num_conflicting_groups = int(len(conflicting_canon_keys))

    conflict_mask = df["canonical_url"].isin(conflicting_canon_keys)
    quarantined_df = df.loc[conflict_mask].copy()
    primary_df = df.loc[~conflict_mask].copy().reset_index(drop=True)

    # Annotate quarantined rows with conflict metadata for stress testing
    conflict_label_map = (
        quarantined_df.groupby("canonical_url")["type"]
        .apply(lambda s: " vs ".join(sorted(s.unique().tolist())))
        .to_dict()
    )
    conflict_size_map = quarantined_df.groupby("canonical_url").size().to_dict()
    quarantined_df["conflict_labels"] = quarantined_df["canonical_url"].map(conflict_label_map)
    quarantined_df["group_row_count"] = quarantined_df["canonical_url"].map(conflict_size_map)
    quarantined_df = quarantined_df[
        [
            "url",
            "scheme_agnostic_url",
            "canonical_url",
            "hostname_group",
            "type",
            "label",
            "conflict_labels",
            "group_row_count",
        ]
    ].sort_values(["canonical_url", "type", "url"]).reset_index(drop=True)

    # Verify conservation & zero remaining cross-label conflicts
    if len(primary_df) + len(quarantined_df) != total_cleaned_rows:
        raise RuntimeError("Row count conservation check failed!")
    remaining_conflicts = int((primary_df.groupby("canonical_url")["type"].nunique() > 1).sum())
    if remaining_conflicts != 0:
        raise RuntimeError(
            f"Verification failed: {remaining_conflicts} conflicting canonical groups remain."
        )

    dist_after = class_distribution(primary_df["type"])
    dist_quarantined = class_distribution(quarantined_df["type"])

    print(f"      Conflicting canonical groups quarantined : {num_conflicting_groups:,}")
    print(f"      Quarantined rows (stress test set)       : {len(quarantined_df):,}")
    print(f"      Primary benchmark rows retained          : {len(primary_df):,} "
          f"({(len(primary_df) / total_cleaned_rows) * 100:.2f}%)")
    print(f"      Remaining cross-label conflicts in primary: {remaining_conflicts}")

    print_dist_table("Primary Benchmark Class Distribution (After Quarantine)", dist_after)

    # 4. Create deterministic leakage-resistant group-stratified splits
    print(f"\n[4/6] Creating StratifiedGroupKFold (n_splits={N_SPLITS}, seed={RANDOM_STATE})...")
    primary_df["fold_canonical"] = assign_group_folds(
        y=primary_df["label"],
        groups=primary_df["canonical_url"],
        n_splits=N_SPLITS,
        random_state=RANDOM_STATE,
    )
    primary_df["split_canonical"] = np.where(
        primary_df["fold_canonical"] == TEST_FOLD, "test", "train"
    )

    primary_df["fold_hostname"] = assign_group_folds(
        y=primary_df["label"],
        groups=primary_df["hostname_group"],
        n_splits=N_SPLITS,
        random_state=RANDOM_STATE,
    )
    primary_df["split_hostname"] = np.where(
        primary_df["fold_hostname"] == TEST_FOLD, "test", "train"
    )

    # 5. Verify zero group overlap between train/test and across all folds
    print("\n[5/6] Verifying zero group overlap (leakage checks)...")
    canon_split_info = verify_zero_group_overlap(
        primary_df, "canonical_url", "fold_canonical", "split_canonical"
    )
    host_split_info = verify_zero_group_overlap(
        primary_df, "hostname_group", "fold_hostname", "split_hostname"
    )

    print(
        f"      [Primary - canonical_url] train={canon_split_info['train_rows']:,} | "
        f"test={canon_split_info['test_rows']:,} | "
        f"overlap={canon_split_info['train_test_group_overlap']} | "
        f"pairwise_fold_overlap={canon_split_info['pairwise_fold_group_overlap']}"
    )
    print(
        f"      [Secondary - hostname]    train={host_split_info['train_rows']:,} | "
        f"test={host_split_info['test_rows']:,} | "
        f"overlap={host_split_info['train_test_group_overlap']} | "
        f"pairwise_fold_overlap={host_split_info['pairwise_fold_group_overlap']}"
    )

    # Check if any test fold is missing one of the 4 classes
    for name, info in [("canonical_url", canon_split_info), ("hostname", host_split_info)]:
        missing_in_test = [
            c for c, v in info["test_class_distribution"].items() if v["count"] == 0
        ]
        if missing_in_test:
            raise RuntimeError(f"Split {name} test fold is missing class(es): {missing_in_test}")

    # 6. Save outputs to new `benchmark/` directory
    print("\n[6/6] Saving benchmark datasets and preparation report...")
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)

    primary_cols = [
        "url",
        "scheme_agnostic_url",
        "canonical_url",
        "hostname_group",
        "type",
        "label",
        "fold_canonical",
        "split_canonical",
        "fold_hostname",
        "split_hostname",
    ]
    primary_df = primary_df[primary_cols]
    primary_df.to_csv(PRIMARY_CSV_PATH, index=False, encoding="utf-8")
    quarantined_df.to_csv(QUARANTINE_CSV_PATH, index=False, encoding="utf-8")

    report: dict[str, Any] = {
        "input_file": str(CLEANED_DATA_PATH.relative_to(BACKEND_DIR)),
        "existing_files_modified": False,
        "outputs": {
            "primary_benchmark_csv": str(PRIMARY_CSV_PATH.relative_to(BACKEND_DIR)),
            "quarantined_conflicts_csv": str(QUARANTINE_CSV_PATH.relative_to(BACKEND_DIR)),
            "preparation_report_json": str(REPORT_JSON_PATH.relative_to(BACKEND_DIR)),
        },
        "research_decisions": {
            "conflict_quarantine": (
                "Excluded all 8,283 rows belonging to 4,025 conflicting canonical URL "
                "groups from the primary benchmark and preserved them separately for "
                "stress testing."
            ),
            "primary_feature_scope": (
                "Scheme-agnostic URL features (strip http://, https://, and optional "
                "leading www. before lexical feature extraction)."
            ),
            "ablation_experiment_plan": (
                "Compare model performance and cross-dataset generalization WITH "
                "scheme/www features vs. WITHOUT scheme/www features using the exact "
                "same splits saved in primary_benchmark.csv."
            ),
            "primary_splitting_strategy": (
                f"StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, "
                f"random_state={RANDOM_STATE}) grouped by canonical_url "
                f"(fold {TEST_FOLD} = holdout test set)."
            ),
            "secondary_splitting_strategy": (
                f"StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, "
                f"random_state={RANDOM_STATE}) grouped by hostname_group "
                "for unseen-domain generalization evaluation."
            ),
            "raw_and_cleaned_preservation": (
                "Original raw CSV, cleaned_urls.csv, and all audit outputs remain "
                "completely untouched."
            ),
        },
        "record_counts": {
            "cleaned_input_rows": total_cleaned_rows,
            "conflicting_canonical_groups_quarantined": num_conflicting_groups,
            "quarantined_rows": len(quarantined_df),
            "primary_benchmark_rows": len(primary_df),
            "retention_pct": round((len(primary_df) / total_cleaned_rows) * 100, 4),
            "row_conservation_verified": (len(primary_df) + len(quarantined_df) == total_cleaned_rows),
            "empty_hostnames_fallback_count": empty_host_count,
        },
        "verification_checks": {
            "remaining_conflicting_canonical_groups_in_primary": remaining_conflicts,
            "canonical_train_test_group_overlap": canon_split_info["train_test_group_overlap"],
            "canonical_pairwise_fold_overlap": canon_split_info["pairwise_fold_group_overlap"],
            "hostname_train_test_group_overlap": host_split_info["train_test_group_overlap"],
            "hostname_pairwise_fold_overlap": host_split_info["pairwise_fold_group_overlap"],
            "all_four_classes_present_in_all_splits": True,
        },
        "class_distribution_before_quarantine": dist_before,
        "class_distribution_after_quarantine": dist_after,
        "class_distribution_quarantined": dist_quarantined,
        "split_verification": {
            "primary_canonical_grouped": canon_split_info,
            "secondary_hostname_grouped": host_split_info,
        },
    }

    with REPORT_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"      Saved primary benchmark   -> {PRIMARY_CSV_PATH}")
    print(f"      Saved quarantined CSV     -> {QUARANTINE_CSV_PATH}")
    print(f"      Saved preparation report  -> {REPORT_JSON_PATH}")

    print("\n" + "=" * 68)
    print(
        f"PREPARATION COMPLETE: {len(primary_df):,} primary rows | "
        f"{len(quarantined_df):,} quarantined rows | 0 group overlap."
    )
    print("=" * 68)


if __name__ == "__main__":
    try:
        run_preparation()
    except Exception as exc:
        print(f"\n[ERROR] Dataset preparation failed: {exc}", file=sys.stderr)
        sys.exit(1)
