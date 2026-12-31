"""
Dataset preprocessing pipeline for Malicious URL Detection.

Reads the raw CSV (`backend/dataset/raw/malicious_urls.csv`) without modifying it,
validates schema and values, normalizes safely, audits for duplicates, label
conflicts, near-duplicate leakage, and scheme bias, encodes the four class labels
deterministically, and writes:
  - backend/dataset/processed/cleaned_urls.csv
  - backend/dataset/processed/label_mapping.json
  - backend/dataset/processed/preprocessing_summary.json

Run from the `backend/` directory:
    python ml/preprocess.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
# Resolve paths relative to `backend/` so the script works regardless of the
# current working directory.
BACKEND_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BACKEND_DIR / "dataset" / "raw" / "malicious_urls.csv"
PROCESSED_DIR = BACKEND_DIR / "dataset" / "processed"
CLEANED_DATA_PATH = PROCESSED_DIR / "cleaned_urls.csv"
LABEL_MAPPING_PATH = PROCESSED_DIR / "label_mapping.json"
SUMMARY_PATH = PROCESSED_DIR / "preprocessing_summary.json"

EXPECTED_COLUMNS = ("url", "type")

# Explicit, fixed label mapping (alphabetical, matching scikit-learn's
# LabelEncoder convention). Hardcoding this avoids silent mapping drift across
# runs, cross-dataset validation, and production FastAPI inference.
LABEL_TO_ID: dict[str, int] = {
    "benign": 0,
    "defacement": 1,
    "malware": 2,
    "phishing": 3,
}
ID_TO_LABEL: dict[str, str] = {str(v): k for k, v in LABEL_TO_ID.items()}
VALID_CLASSES = set(LABEL_TO_ID.keys())

# Documented duplicate & conflict handling policy
CONFLICT_POLICY = (
    "drop_all: Remove every row for a URL that appears with more than one "
    "distinct class label, because the true label is ambiguous without "
    "external verification."
)
EXACT_DUPLICATE_POLICY = (
    "keep_first: After removing conflicting-label URLs, drop exact (url, type) "
    "duplicates while keeping the first occurrence in original file order."
)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def load_raw_dataset(path: Path) -> pd.DataFrame:
    """Load the raw CSV file safely without modifying it."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at: {path}\n"
            "Verify that `malicious_urls.csv` is inside `backend/dataset/raw/`."
        )

    try:
        df = pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Raw dataset file is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Failed to parse CSV file {path}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Loaded dataset contains 0 rows: {path}")

    return df


def validate_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Validate expected columns and inspect initial data types."""
    actual_columns = list(df.columns)
    missing_columns = [col for col in EXPECTED_COLUMNS if col not in actual_columns]
    extra_columns = [col for col in actual_columns if col not in EXPECTED_COLUMNS]

    if missing_columns:
        raise ValueError(
            f"Missing required column(s): {missing_columns}. "
            f"Found columns: {actual_columns}"
        )

    dtypes_info = {col: str(dtype) for col, dtype in df.dtypes.items()}
    return {
        "actual_columns": actual_columns,
        "extra_columns": extra_columns,
        "dtypes_before_cleaning": dtypes_info,
    }


def class_distribution(series: pd.Series) -> dict[str, dict[str, Any]]:
    """Compute sorted class counts and percentages."""
    total = len(series)
    counts = series.value_counts(dropna=False).sort_index()
    result: dict[str, dict[str, Any]] = {}
    for cls, count in counts.items():
        key = "<MISSING>" if pd.isna(cls) else str(cls)
        pct = round((int(count) / total) * 100, 4) if total else 0.0
        result[key] = {"count": int(count), "percentage": pct}
    return result


def normalize_url_series(urls: pd.Series) -> tuple[pd.Series, int]:
    """
    Apply minimal, safe normalization to URLs:
      - Cast non-null values to string
      - Strip leading/trailing whitespace
      - Remove embedded CR/LF/TAB characters if present

    Intentionally does NOT:
      - Lowercase the full URL (paths and query parameters can be case-sensitive)
      - Add or strip http:// or https://
      - Strip trailing slashes, ports, or query parameters
    """
    has_control = urls.str.contains(r"[\r\n\t]", regex=True, na=False)
    control_count = int(has_control.sum())

    normalized = (
        urls.str.replace(r"[\r\n\t]", "", regex=True)
        .str.strip()
    )
    return normalized, control_count


def audit_near_duplicates_and_bias(df: pd.DataFrame) -> dict[str, Any]:
    """
    Audit (read-only) for potential dataset leakage and class-level scheme bias.
    Does NOT modify or drop any rows from `df`.
    """
    # Temporary canonical form solely for auditing near-duplicate URLs.
    # Strips scheme, optional leading 'www.', and trailing '/', then lowercases.
    canonical = (
        df["url"]
        .str.lower()
        .str.replace(r"^https?://", "", regex=True)
        .str.replace(r"^www\.", "", regex=True)
        .str.rstrip("/")
    )

    total_rows = len(df)
    unique_canonical = int(canonical.nunique())
    near_dup_excess = total_rows - unique_canonical

    # Check if any canonical URL maps to multiple different classes
    canon_label_counts = df.groupby(canonical)["type"].nunique()
    canon_conflicts = int((canon_label_counts > 1).sum())

    # Audit scheme presence by class to expose potential spurious correlation
    scheme_series = pd.Series("none", index=df.index)
    scheme_series[df["url"].str.lower().str.startswith("http://")] = "http://"
    scheme_series[df["url"].str.lower().str.startswith("https://")] = "https://"

    scheme_table = pd.crosstab(df["type"], scheme_series, normalize="index") * 100
    scheme_by_class: dict[str, dict[str, float]] = {}
    for cls in sorted(df["type"].unique()):
        scheme_by_class[cls] = {
            scheme: round(float(scheme_table.loc[cls, scheme]), 2)
            for scheme in scheme_table.columns
        }

    # Audit exact URL length stats (helpful for sanity-checking weird strings)
    url_lengths = df["url"].str.len()
    very_short_count = int((url_lengths < 4).sum())

    return {
        "canonical_unique_urls": unique_canonical,
        "near_duplicate_excess_rows": near_dup_excess,
        "canonical_conflicting_label_urls": canon_conflicts,
        "very_short_urls_lt_4_chars": very_short_count,
        "scheme_distribution_pct_by_class": scheme_by_class,
    }


def print_distribution(title: str, dist: dict[str, dict[str, Any]]) -> None:
    """Pretty-print a class distribution table."""
    print(f"\n{title}")
    print("-" * 52)
    print(f"{'Class':<15} {'Count':>12} {'Percentage':>12}")
    print("-" * 52)
    for cls, stats in dist.items():
        print(f"{cls:<15} {stats['count']:>12,} {stats['percentage']:>11.2f}%")


def run_preprocessing() -> None:
    """Execute the full preprocessing pipeline."""
    print("=" * 65)
    print("MALICIOUS URL DETECTION - DATASET PREPROCESSING PIPELINE")
    print("=" * 65)

    # 1. Load raw dataset
    print(f"\n[1/9] Loading raw dataset from: {RAW_DATA_PATH}")
    df = load_raw_dataset(RAW_DATA_PATH)
    initial_row_count = len(df)
    print(f"      Loaded {initial_row_count:,} records and {df.shape[1]} columns.")

    # 2. Inspect data types & validate schema
    print("\n[2/9] Validating schema and inspecting data types...")
    schema_info = validate_schema(df)
    print(f"      Columns: {schema_info['actual_columns']}")
    print(f"      Dtypes : {schema_info['dtypes_before_cleaning']}")
    if schema_info["extra_columns"]:
        print(f"      WARNING: Extra columns ignored: {schema_info['extra_columns']}")

    # Keep only the expected columns for downstream processing
    df = df.loc[:, list(EXPECTED_COLUMNS)].copy()

    # Record missing values BEFORE any transformation
    missing_before = {col: int(df[col].isna().sum()) for col in EXPECTED_COLUMNS}
    print(f"      Missing values (raw): {missing_before}")

    # 3. Record initial class distribution (before cleaning)
    dist_before = class_distribution(df["type"])
    print_distribution("[3/9] Class Distribution BEFORE Cleaning", dist_before)

    # 4. Drop rows with missing (NaN/null) url or type explicitly
    null_mask = df["url"].isna() | df["type"].isna()
    removed_null_rows = int(null_mask.sum())
    if removed_null_rows > 0:
        df = df.loc[~null_mask].copy()
    print(f"\n[4/9] Removed rows with missing (NaN) values: {removed_null_rows:,}")

    # 5. Normalize URL and category values carefully
    print("\n[5/9] Normalizing URLs and category labels...")
    df["url"] = df["url"].astype(str)
    df["type"] = df["type"].astype(str)

    raw_urls_before_norm = df["url"].copy()
    df["url"], control_char_rows = normalize_url_series(df["url"])
    urls_whitespace_changed = int((raw_urls_before_norm != df["url"]).sum())

    raw_types_before_norm = df["type"].copy()
    df["type"] = df["type"].str.strip().str.lower()
    types_norm_changed = int((raw_types_before_norm != df["type"]).sum())

    print(f"      URLs trimmed / control-cleaned : {urls_whitespace_changed:,}")
    print(f"      URLs containing CR/LF/TAB      : {control_char_rows:,}")
    print(f"      Labels trimmed / lowercased    : {types_norm_changed:,}")

    # Check empty strings and invalid/unexpected class labels
    empty_url_mask = df["url"].eq("")
    removed_empty_urls = int(empty_url_mask.sum())
    if removed_empty_urls > 0:
        df = df.loc[~empty_url_mask].copy()

    invalid_label_mask = ~df["type"].isin(VALID_CLASSES)
    removed_invalid_labels = int(invalid_label_mask.sum())
    invalid_label_values = (
        df.loc[invalid_label_mask, "type"].value_counts().to_dict()
        if removed_invalid_labels > 0
        else {}
    )
    if removed_invalid_labels > 0:
        df = df.loc[~invalid_label_mask].copy()

    print(f"      Removed empty/blank URLs       : {removed_empty_urls:,}")
    print(f"      Removed invalid class labels   : {removed_invalid_labels:,}")
    if invalid_label_values:
        print(f"      Invalid label breakdown        : {invalid_label_values}")

    # 6. Duplicate & conflicting-label detection and removal
    print("\n[6/9] Auditing duplicates and conflicting labels...")
    exact_dup_count_before = int(df.duplicated(subset=["url", "type"]).sum())
    url_dup_count_before = int(df.duplicated(subset=["url"]).sum())

    # Identify URLs that have MORE THAN ONE distinct class label
    label_counts_per_url = df.groupby("url")["type"].nunique()
    conflicting_urls = label_counts_per_url[label_counts_per_url > 1].index
    num_conflicting_unique_urls = int(len(conflicting_urls))

    conflict_mask = df["url"].isin(conflicting_urls)
    removed_conflict_rows = int(conflict_mask.sum())

    # Save a few concrete examples of conflicting URLs for the summary report
    conflict_examples: list[dict[str, Any]] = []
    if num_conflicting_unique_urls > 0:
        sample_df = (
            df.loc[conflict_mask]
            .groupby("url")["type"]
            .apply(lambda s: sorted(s.unique().tolist()))
            .head(10)
        )
        conflict_examples = [
            {"url": url, "labels": labels} for url, labels in sample_df.items()
        ]
        # Apply documented conflict policy: drop ALL rows for ambiguous URLs
        df = df.loc[~conflict_mask].copy()

    # Apply documented exact duplicate policy: keep first occurrence
    before_exact_dedup = len(df)
    df = df.drop_duplicates(subset=["url", "type"], keep="first").reset_index(drop=True)
    removed_exact_duplicates = before_exact_dedup - len(df)

    print(f"      Duplicate (url, type) rows found : {exact_dup_count_before:,}")
    print(f"      Duplicate url-only rows found    : {url_dup_count_before:,}")
    print(f"      Conflicting unique URLs          : {num_conflicting_unique_urls:,}")
    print(f"      Removed conflicting-label rows   : {removed_conflict_rows:,}")
    print(f"      Removed exact duplicate rows     : {removed_exact_duplicates:,}")

    # Sanity check: ensure no duplicate URLs remain after cleaning
    remaining_url_dups = int(df["url"].duplicated().sum())
    if remaining_url_dups != 0:
        raise RuntimeError(
            f"Unexpected state: {remaining_url_dups} duplicate URLs remain after cleaning."
        )

    # 7. Audit near-duplicates & potential dataset bias / leakage
    print("\n[7/9] Auditing near-duplicate leakage & scheme bias (read-only)...")
    audit = audit_near_duplicates_and_bias(df)
    print(
        f"      Canonical unique URLs (no scheme/www/case/trailing '/'): "
        f"{audit['canonical_unique_urls']:,}"
    )
    print(
        f"      Near-duplicate excess rows (keep for now, split carefully!): "
        f"{audit['near_duplicate_excess_rows']:,}"
    )
    print(
        f"      Canonical URLs with cross-label collisions: "
        f"{audit['canonical_conflicting_label_urls']:,}"
    )
    print(f"      Very short URLs (< 4 chars): {audit['very_short_urls_lt_4_chars']:,}")
    print("      URL scheme distribution by class (%):")
    for cls, schemes in audit["scheme_distribution_pct_by_class"].items():
        scheme_str = ", ".join(f"{k}: {v:.1f}%" for k, v in schemes.items())
        print(f"        - {cls:<12}: {scheme_str}")

    # 8. Encode class labels deterministically
    print("\n[8/9] Encoding class labels with fixed mapping...")
    df["label"] = df["type"].map(LABEL_TO_ID)
    if df["label"].isna().any():
        raise RuntimeError("Label encoding produced unexpected NaN values.")
    df["label"] = df["label"].astype("int64")
    print(f"      Label mapping: {LABEL_TO_ID}")

    # Verify post-cleaning class distribution & confirm all 4 classes exist
    dist_after = class_distribution(df["type"])
    print_distribution("Class Distribution AFTER Cleaning", dist_after)

    missing_classes = VALID_CLASSES - set(df["type"].unique())
    if missing_classes:
        raise RuntimeError(
            f"Cleaning unexpectedly eliminated class(es): {sorted(missing_classes)}"
        )

    final_row_count = len(df)
    total_removed = initial_row_count - final_row_count

    # 9. Save processed dataset, label mapping, and preprocessing summary
    print("\n[9/9] Saving processed outputs...")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(CLEANED_DATA_PATH, index=False, encoding="utf-8")
    with LABEL_MAPPING_PATH.open("w", encoding="utf-8") as f:
        json.dump(
            {"label_to_id": LABEL_TO_ID, "id_to_label": ID_TO_LABEL},
            f,
            indent=2,
        )

    summary: dict[str, Any] = {
        "input_file": str(RAW_DATA_PATH.relative_to(BACKEND_DIR)),
        "output_file": str(CLEANED_DATA_PATH.relative_to(BACKEND_DIR)),
        "label_mapping_file": str(LABEL_MAPPING_PATH.relative_to(BACKEND_DIR)),
        "schema": schema_info,
        "dtypes_after_cleaning": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "policies": {
            "url_normalization": (
                "strip leading/trailing whitespace and remove CR/LF/TAB only; "
                "preserve case, scheme, trailing slash, and query parameters."
            ),
            "label_normalization": "strip leading/trailing whitespace and lowercase.",
            "conflict_policy": CONFLICT_POLICY,
            "exact_duplicate_policy": EXACT_DUPLICATE_POLICY,
            "balancing": "none (no SMOTE, oversampling, or class dropping).",
        },
        "record_counts": {
            "initial_rows": initial_row_count,
            "removed_null_rows": removed_null_rows,
            "removed_empty_urls": removed_empty_urls,
            "removed_invalid_labels": removed_invalid_labels,
            "removed_conflicting_label_rows": removed_conflict_rows,
            "removed_exact_duplicates": removed_exact_duplicates,
            "total_removed_rows": total_removed,
            "final_rows": final_row_count,
            "retention_pct": round((final_row_count / initial_row_count) * 100, 4),
        },
        "normalization_stats": {
            "missing_values_raw": missing_before,
            "urls_whitespace_or_control_changed": urls_whitespace_changed,
            "urls_with_control_chars": control_char_rows,
            "labels_trimmed_or_lowercased": types_norm_changed,
            "invalid_label_values": invalid_label_values,
        },
        "duplicate_audit": {
            "exact_duplicate_rows_before_dedup": exact_dup_count_before,
            "url_only_duplicate_rows_before_dedup": url_dup_count_before,
            "conflicting_unique_urls": num_conflicting_unique_urls,
            "conflict_examples_sample": conflict_examples,
            "remaining_duplicate_urls": remaining_url_dups,
        },
        "leakage_and_bias_audit": audit,
        "label_mapping": LABEL_TO_ID,
        "class_distribution_before": dist_before,
        "class_distribution_after": dist_after,
    }

    with SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"      Saved cleaned dataset  -> {CLEANED_DATA_PATH}")
    print(f"      Saved label mapping    -> {LABEL_MAPPING_PATH}")
    print(f"      Saved summary report   -> {SUMMARY_PATH}")

    print("\n" + "=" * 65)
    print(
        f"DONE: {initial_row_count:,} -> {final_row_count:,} rows "
        f"({total_removed:,} removed, "
        f"{(final_row_count / initial_row_count) * 100:.2f}% retained)."
    )
    print("=" * 65)


if __name__ == "__main__":
    try:
        run_preprocessing()
    except Exception as exc:
        print(f"\n[ERROR] Preprocessing failed: {exc}", file=sys.stderr)
        sys.exit(1)
