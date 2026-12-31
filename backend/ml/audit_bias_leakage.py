"""
Dataset Bias and Leakage Audit for Malicious URL Detection.

Reads the cleaned dataset (`backend/dataset/processed/cleaned_urls.csv`)
strictly READ-ONLY — never modifies or deletes any records from it or from raw
files. Performs a quantitative audit of:
  1. Canonical URL cross-label collisions (exported to CSV)
  2. Formatting differences vs. genuine label inconsistency
  3. URL scheme distribution (http://, https://, none, other) across classes
  4. Potential shortcut features & collection bias (Cramér's V + host overlap)
  5. Near-duplicate patterns (same-label vs. cross-label)
  6. Evidence-based, leakage-resistant train/test splitting recommendation
  7. Publication-ready Matplotlib/Seaborn plots & detailed JSON audit report

Run from the `backend/` directory:
    python ml/audit_bias_leakage.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless/script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency

# ---------------------------------------------------------------------------
# Configuration & Paths
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent.parent
CLEANED_DATA_PATH = BACKEND_DIR / "dataset" / "processed" / "cleaned_urls.csv"
AUDIT_DIR = BACKEND_DIR / "dataset" / "processed" / "audit"
PLOTS_DIR = AUDIT_DIR / "plots"
CONFLICTS_CSV_PATH = AUDIT_DIR / "canonical_conflicts.csv"
REPORT_JSON_PATH = AUDIT_DIR / "bias_leakage_audit_report.json"

CLASS_ORDER = ["benign", "defacement", "malware", "phishing"]
CLASS_COLORS = {
    "benign": "#2E86AB",
    "defacement": "#F6AE2D",
    "malware": "#D7263D",
    "phishing": "#7A3B69",
}

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.bbox"] = "tight"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def extract_scheme(urls: pd.Series) -> pd.Series:
    """Categorize URL scheme without modifying the original URL."""
    lower = urls.str.lower()
    scheme = pd.Series("none", index=urls.index, dtype="object")
    scheme[lower.str.startswith("http://")] = "http://"
    scheme[lower.str.startswith("https://")] = "https://"
    # Catch rare non-http(s) explicit schemes like ftp://
    other_mask = (scheme == "none") & lower.str.contains(r"^[a-z][a-z0-9+.\-]*://", regex=True)
    scheme[other_mask] = "other"
    return scheme


def extract_hostname(urls: pd.Series) -> pd.Series:
    """Fast vectorized hostname extraction (strips scheme, path, query, port)."""
    no_scheme = urls.str.lower().str.replace(r"^[a-z][a-z0-9+.\-]*://", "", regex=True)
    host_port = no_scheme.str.split(r"[/?#]", n=1, regex=True).str[0]
    # Remove userinfo if present (user:pass@host)
    host_port = host_port.str.split("@").str[-1]
    # Remove port suffix for standard hostnames
    host = host_port.str.split(":", n=1).str[0]
    # Normalize optional leading www. for domain-overlap auditing
    return host.str.replace(r"^www\.", "", regex=True).str.strip()


def canonicalize_urls(urls: pd.Series) -> pd.Series:
    """
    Create a temporary canonical key for near-duplicate & collision auditing:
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


def cramers_v(x: pd.Series, y: pd.Series) -> tuple[float, float, float]:
    """
    Compute bias-corrected Cramér's V effect size, chi-square statistic,
    and p-value for two categorical Series.
    """
    table = pd.crosstab(x, y)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0, 0.0, 1.0
    chi2, p_val, _, _ = chi2_contingency(table)
    n = table.sum().sum()
    if n <= 1:
        return 0.0, float(chi2), float(p_val)
    phi2 = chi2 / n
    r, k = table.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rcorr = r - ((r - 1) ** 2) / (n - 1)
    kcorr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    v = float(np.sqrt(phi2corr / denom)) if denom > 0 else 0.0
    return v, float(chi2), float(p_val)


# ---------------------------------------------------------------------------
# Audit Modules
# ---------------------------------------------------------------------------
def audit_canonical_collisions_and_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """
    Investigate canonical URL duplicates and cross-label collisions.
    Exports conflicting rows to `CONFLICTS_CSV_PATH` without modifying `df`.
    """
    canon = df["canonical_url"]
    total_rows = len(df)
    unique_canon = int(canon.nunique())
    excess_near_dups = total_rows - unique_canon

    # Label count and row count per canonical URL
    grouped = df.groupby("canonical_url", sort=False)
    n_labels = grouped["type"].nunique()
    group_sizes = grouped.size()

    conflict_keys = n_labels[n_labels > 1].index
    same_label_dup_keys = n_labels[(n_labels == 1)].index.intersection(
        group_sizes[group_sizes > 1].index
    )

    conflict_mask = df["canonical_url"].isin(conflict_keys)
    same_dup_mask = df["canonical_url"].isin(same_label_dup_keys)

    conflicts_df = df.loc[conflict_mask].copy()
    num_conflict_keys = int(len(conflict_keys))
    num_conflict_rows = int(len(conflicts_df))
    num_same_dup_keys = int(len(same_label_dup_keys))
    num_same_dup_rows = int(same_dup_mask.sum())
    num_same_dup_excess = num_same_dup_rows - num_same_dup_keys

    # Analyze formatting differences driving conflicts
    # Compare scheme, www., trailing slash, and case within each conflicting group
    def _has_diff(col: str) -> pd.Series:
        return conflicts_df.groupby("canonical_url")[col].nunique() > 1

    conflicts_df["url_lower"] = conflicts_df["url"].str.lower()
    scheme_diff_s = _has_diff("scheme")
    www_diff_s = _has_diff("has_www")
    slash_diff_s = _has_diff("has_trailing_slash")
    # True case-only difference: more than 1 raw string after stripping scheme/www/slash
    stripped_no_lower = (
        conflicts_df["url"]
        .str.replace(r"^https?://", "", regex=True)
        .str.replace(r"^www\.", "", regex=True)
        .str.rstrip("/")
    )
    case_diff_s = conflicts_df.assign(_snl=stripped_no_lower).groupby("canonical_url")["_snl"].nunique() > 1

    # Labels combination per conflicting canonical URL
    label_combos = (
        conflicts_df.groupby("canonical_url")["type"]
        .apply(lambda s: " vs ".join(sorted(s.unique().tolist())))
    )
    combo_counts = label_combos.value_counts().to_dict()

    # Format difference classification per conflicting canonical URL
    diff_flags = pd.DataFrame({
        "scheme_diff": scheme_diff_s,
        "www_diff": www_diff_s,
        "trailing_slash_diff": slash_diff_s,
        "case_diff": case_diff_s,
    })
    any_fmt_diff = diff_flags.any(axis=1)

    # Check specifically: formatting difference across ALL conflicting rows vs
    # whether scheme difference alone is present
    formatting_diff_counts = {
        "scheme_diff": int(diff_flags["scheme_diff"].sum()),
        "www_diff": int(diff_flags["www_diff"].sum()),
        "trailing_slash_diff": int(diff_flags["trailing_slash_diff"].sum()),
        "case_diff": int(diff_flags["case_diff"].sum()),
        "any_formatting_diff": int(any_fmt_diff.sum()),
        "only_scheme_diff": int(
            (
                diff_flags["scheme_diff"]
                & ~diff_flags["www_diff"]
                & ~diff_flags["trailing_slash_diff"]
                & ~diff_flags["case_diff"]
            ).sum()
        ),
        "no_formatting_diff_exact_match": int((~any_fmt_diff).sum()),
    }

    # Check which class pairs dominate collisions
    # Add conflict metadata columns and export CSV
    label_combo_map = label_combos.to_dict()
    group_size_map = conflicts_df.groupby("canonical_url").size().to_dict()
    export_df = conflicts_df.assign(
        conflict_labels=conflicts_df["canonical_url"].map(label_combo_map),
        group_row_count=conflicts_df["canonical_url"].map(group_size_map),
        diff_scheme=conflicts_df["canonical_url"].map(scheme_diff_s.to_dict()),
        diff_www=conflicts_df["canonical_url"].map(www_diff_s.to_dict()),
        diff_trailing_slash=conflicts_df["canonical_url"].map(slash_diff_s.to_dict()),
        diff_case=conflicts_df["canonical_url"].map(case_diff_s.to_dict()),
    )[[
        "canonical_url",
        "url",
        "type",
        "label",
        "scheme",
        "has_www",
        "has_trailing_slash",
        "conflict_labels",
        "group_row_count",
        "diff_scheme",
        "diff_www",
        "diff_trailing_slash",
        "diff_case",
    ]].sort_values(["canonical_url", "type", "url"])

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    export_df.to_csv(CONFLICTS_CSV_PATH, index=False, encoding="utf-8")

    # Near-duplicate & conflict row counts by class
    same_dup_excess_by_class: dict[str, int] = {}
    same_dup_df = df.loc[same_dup_mask]
    for cls in CLASS_ORDER:
        cls_sub = same_dup_df.loc[same_dup_df["type"] == cls]
        same_dup_excess_by_class[cls] = int(len(cls_sub) - cls_sub["canonical_url"].nunique())

    conflict_rows_by_class = (
        conflicts_df["type"].value_counts().reindex(CLASS_ORDER, fill_value=0).to_dict()
    )
    conflict_rows_by_class = {k: int(v) for k, v in conflict_rows_by_class.items()}

    # Group size distribution for canonical URLs with size >= 2
    multi_sizes = group_sizes[group_sizes > 1]
    size_dist = {
        "2": int((multi_sizes == 2).sum()),
        "3": int((multi_sizes == 3).sum()),
        "4_to_5": int(((multi_sizes >= 4) & (multi_sizes <= 5)).sum()),
        "6_plus": int((multi_sizes >= 6).sum()),
        "max_group_size": int(multi_sizes.max()) if len(multi_sizes) else 1,
    }

    # Sample 10 concrete conflicts (sorted deterministically)
    sample_examples = []
    for canon_url in sorted(conflict_keys)[:10]:
        sub = export_df.loc[export_df["canonical_url"] == canon_url]
        sample_examples.append({
            "canonical_url": canon_url,
            "rows": sub[["url", "type", "scheme", "has_www", "has_trailing_slash"]].to_dict(
                orient="records"
            ),
        })

    # Same-label formatting differences
    same_dup_scheme_diff = int(
        (same_dup_df.groupby("canonical_url")["scheme"].nunique() > 1).sum()
    )
    same_dup_slash_diff = int(
        (same_dup_df.groupby("canonical_url")["has_trailing_slash"].nunique() > 1).sum()
    )
    same_dup_www_diff = int(
        (same_dup_df.groupby("canonical_url")["has_www"].nunique() > 1).sum()
    )

    return {
        "total_rows": total_rows,
        "unique_canonical_urls": unique_canon,
        "total_excess_near_duplicate_rows": excess_near_dups,
        "cross_label_conflicts": {
            "unique_canonical_urls": num_conflict_keys,
            "total_rows": num_conflict_rows,
            "pct_of_dataset": round((num_conflict_rows / total_rows) * 100, 4),
            "label_pair_counts": {k: int(v) for k, v in combo_counts.items()},
            "rows_by_class": conflict_rows_by_class,
            "formatting_differences": formatting_diff_counts,
            "sample_examples": sample_examples,
            "exported_csv": str(CONFLICTS_CSV_PATH.relative_to(BACKEND_DIR)),
        },
        "same_label_near_duplicates": {
            "unique_canonical_urls": num_same_dup_keys,
            "total_rows": num_same_dup_rows,
            "excess_rows": num_same_dup_excess,
            "excess_rows_by_class": same_dup_excess_by_class,
            "groups_with_scheme_diff": same_dup_scheme_diff,
            "groups_with_trailing_slash_diff": same_dup_slash_diff,
            "groups_with_www_diff": same_dup_www_diff,
        },
        "multi_row_canonical_group_sizes": size_dist,
    }


def audit_scheme_and_shortcuts(df: pd.DataFrame) -> dict[str, Any]:
    """
    Quantify scheme bias and potential shortcut features using Cramér's V,
    plus URL length distributions and hostname overlap across classes.
    """
    scheme_counts = pd.crosstab(df["type"], df["scheme"]).reindex(CLASS_ORDER, fill_value=0)
    scheme_pct = (scheme_counts.div(scheme_counts.sum(axis=1), axis=0) * 100).round(2)

    scheme_summary: dict[str, dict[str, Any]] = {}
    for cls in CLASS_ORDER:
        scheme_summary[cls] = {
            s: {
                "count": int(scheme_counts.loc[cls, s]) if s in scheme_counts.columns else 0,
                "pct": float(scheme_pct.loc[cls, s]) if s in scheme_pct.columns else 0.0,
            }
            for s in ["http://", "https://", "none", "other"]
        }

    # Evaluate potential shortcut / collection-bias indicators with Cramér's V
    shortcut_cols = {
        "scheme": "URL scheme (http/https/none/other)",
        "has_scheme": "Has explicit http(s):// prefix",
        "has_www": "Has leading www. subdomain",
        "has_trailing_slash": "Ends with trailing '/'",
        "has_query": "Contains query string '?'",
        "has_uppercase": "Contains uppercase character",
        "has_port": "Contains explicit port (:digits)",
        "is_ipv4_host": "Hostname is an IPv4 address",
    }

    shortcut_metrics: dict[str, dict[str, Any]] = {}
    for col, description in shortcut_cols.items():
        v, chi2, p_val = cramers_v(df[col], df["type"])
        class_rates = {}
        if col != "scheme":
            rates = df.groupby("type")[col].mean() * 100
            class_rates = {cls: round(float(rates.get(cls, 0.0)), 2) for cls in CLASS_ORDER}
        shortcut_metrics[col] = {
            "description": description,
            "cramers_v": round(v, 4),
            "chi2": round(chi2, 2),
            "p_value": float(p_val),
            "positive_rate_pct_by_class": class_rates,
        }

    # Naive single-feature accuracy check using `scheme` alone (majority class per scheme)
    majority_map = df.groupby("scheme")["type"].agg(lambda s: s.value_counts().idxmax())
    naive_pred = df["scheme"].map(majority_map)
    scheme_only_accuracy = round(float((naive_pred == df["type"]).mean() * 100), 2)

    # URL length statistics by class
    url_len_stats: dict[str, dict[str, float]] = {}
    for cls in CLASS_ORDER:
        lens = df.loc[df["type"] == cls, "url_length"]
        url_len_stats[cls] = {
            "min": int(lens.min()),
            "p25": round(float(lens.quantile(0.25)), 1),
            "median": round(float(lens.median()), 1),
            "mean": round(float(lens.mean()), 1),
            "p75": round(float(lens.quantile(0.75)), 1),
            "p95": round(float(lens.quantile(0.95)), 1),
            "max": int(lens.max()),
        }

    # Hostname concentration & cross-class domain overlap
    host_label_counts = df.groupby("hostname")["type"].nunique()
    unique_hosts = int(len(host_label_counts))
    multi_class_hosts = int((host_label_counts > 1).sum())
    hosts_per_class = {
        cls: int(df.loc[df["type"] == cls, "hostname"].nunique()) for cls in CLASS_ORDER
    }
    top_hosts_per_class: dict[str, list[dict[str, Any]]] = {}
    for cls in CLASS_ORDER:
        top5 = df.loc[df["type"] == cls, "hostname"].value_counts().head(5)
        top_hosts_per_class[cls] = [
            {"hostname": str(h), "count": int(c)} for h, c in top5.items()
        ]

    # Top-10 host concentration (% of class rows in top 10 hostnames)
    top10_concentration = {}
    for cls in CLASS_ORDER:
        cls_df = df.loc[df["type"] == cls]
        top10_sum = cls_df["hostname"].value_counts().head(10).sum()
        top10_concentration[cls] = round(float((top10_sum / len(cls_df)) * 100), 2)

    return {
        "scheme_distribution_by_class": scheme_summary,
        "scheme_only_majority_accuracy_pct": scheme_only_accuracy,
        "scheme_majority_class_map": majority_map.to_dict(),
        "shortcut_feature_associations": shortcut_metrics,
        "url_length_stats_by_class": url_len_stats,
        "hostname_audit": {
            "unique_hostnames_total": unique_hosts,
            "hostnames_appearing_in_multiple_classes": multi_class_hosts,
            "pct_multi_class_hostnames": round((multi_class_hosts / unique_hosts) * 100, 2)
            if unique_hosts
            else 0.0,
            "unique_hostnames_by_class": hosts_per_class,
            "top10_host_concentration_pct_by_class": top10_concentration,
            "top5_hosts_by_class": top_hosts_per_class,
        },
    }


def build_splitting_recommendation(
    collision_audit: dict[str, Any], shortcut_audit: dict[str, Any]
) -> dict[str, Any]:
    """Produce an evidence-backed, leakage-resistant train/test splitting recommendation."""
    conflict_count = collision_audit["cross_label_conflicts"]["unique_canonical_urls"]
    conflict_rows = collision_audit["cross_label_conflicts"]["total_rows"]
    same_dup_excess = collision_audit["same_label_near_duplicates"]["excess_rows"]
    multi_class_hosts = shortcut_audit["hostname_audit"][
        "hostnames_appearing_in_multiple_classes"
    ]

    return {
        "recommended_primary_split": "StratifiedGroupKFold (n_splits=5) or 80/20 group-stratified holdout grouped by canonical_url",
        "why_random_split_fails": (
            f"A naive random stratified split leaks {same_dup_excess:,} same-label "
            f"near-duplicate rows and splits {conflict_count:,} cross-label conflicting "
            f"canonical URLs ({conflict_rows:,} rows) across train and test, inflating "
            "offline metrics."
        ),
        "strict_generalization_split": (
            "Secondary benchmark: StratifiedGroupKFold grouped by normalized hostname "
            "(to evaluate unseen-domain generalization, since "
            f"{multi_class_hosts:,} hostnames appear in multiple classes and heavily "
            "concentrated domains can inflate accuracy)."
        ),
        "conflict_handling_options_before_training": [
            (
                "Option A (Recommended for clean benchmark): Quarantine/exclude the "
                f"{conflict_rows:,} rows from the {conflict_count:,} canonical "
                "cross-label conflicts into a separate review file before final training, "
                "and report both clean-set and full-set cross-validation scores."
            ),
            (
                "Option B (Conservative stress test): Keep conflicts only inside a "
                "canonical_url-grouped split so identical canonical URLs never appear "
                "in both train and test."
            ),
        ],
        "scheme_bias_mitigation": (
            "Create a scheme-agnostic feature set (strip http:// and https:// before "
            "extracting lexical features, or run an ablation study: WITH scheme features "
            "vs. WITHOUT scheme features) so you can quantify and prove your model does "
            "not rely on the 100% http:// defacement shortcut."
        ),
        "imbalance_handling": (
            "Malware is 3.69% of cleaned data. Keep the test set untouched with its real "
            "class distribution; use class_weight='balanced' (or tuned weights) during "
            "training and report Macro-F1, per-class Precision/Recall/F1, and PR-AUC — "
            "not accuracy alone."
        ),
    }


# ---------------------------------------------------------------------------
# Visualization Generators
# ---------------------------------------------------------------------------
def generate_plots(
    df: pd.DataFrame,
    collision_audit: dict[str, Any],
    shortcut_audit: dict[str, Any],
) -> list[str]:
    """Generate and save all audit plots to `PLOTS_DIR`."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    saved_plots: list[str] = []

    # 1. Class distribution (cleaned dataset)
    counts = df["type"].value_counts().reindex(CLASS_ORDER)
    pcts = (counts / len(df)) * 100
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(
        CLASS_ORDER,
        counts.values,
        color=[CLASS_COLORS[c] for c in CLASS_ORDER],
        edgecolor="white",
    )
    for bar, count, pct in zip(bars, counts.values, pcts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5000,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_title("Cleaned Dataset Class Distribution (n = 641,113)", fontweight="bold")
    ax.set_ylabel("Number of URLs")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    out = PLOTS_DIR / "01_class_distribution.png"
    fig.savefig(out)
    plt.close(fig)
    saved_plots.append(str(out.relative_to(BACKEND_DIR)))

    # 2. Scheme distribution by class (stacked horizontal bar)
    scheme_order = ["http://", "https://", "none", "other"]
    scheme_colors = ["#E07A5F", "#3D8B6E", "#8D99AE", "#4A4E69"]
    scheme_pct_df = pd.DataFrame(
        {
            s: [
                shortcut_audit["scheme_distribution_by_class"][cls][s]["pct"]
                for cls in CLASS_ORDER
            ]
            for s in scheme_order
        },
        index=CLASS_ORDER,
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    left = np.zeros(len(CLASS_ORDER))
    for s, color in zip(scheme_order, scheme_colors):
        vals = scheme_pct_df[s].values
        bars = ax.barh(CLASS_ORDER, vals, left=left, label=s, color=color, edgecolor="white")
        for idx, v in enumerate(vals):
            if v >= 6.0:
                ax.text(
                    left[idx] + v / 2,
                    idx,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                )
        left += vals
    ax.set_title("URL Scheme Distribution by Class (Severe Collection Bias)", fontweight="bold")
    ax.set_xlabel("Percentage of Class (%)")
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.legend(title="Scheme", bbox_to_anchor=(1.02, 1), loc="upper left")
    out = PLOTS_DIR / "02_scheme_distribution_by_class.png"
    fig.savefig(out)
    plt.close(fig)
    saved_plots.append(str(out.relative_to(BACKEND_DIR)))

    # 3. Shortcut feature Cramér's V ranking
    sc_items = sorted(
        shortcut_audit["shortcut_feature_associations"].items(),
        key=lambda kv: kv[1]["cramers_v"],
    )
    sc_labels = [k for k, _ in sc_items]
    sc_vals = [v["cramers_v"] for _, v in sc_items]
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    colors = ["#D7263D" if v >= 0.40 else "#F6AE2D" if v >= 0.20 else "#2E86AB" for v in sc_vals]
    bars = ax.barh(sc_labels, sc_vals, color=colors, edgecolor="white")
    for bar, v in zip(bars, sc_vals):
        ax.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
    ax.axvline(0.40, color="#D7263D", linestyle="--", linewidth=1, alpha=0.7, label="High shortcut risk (≥ 0.40)")
    ax.axvline(0.20, color="#F6AE2D", linestyle="--", linewidth=1, alpha=0.7, label="Moderate association (≥ 0.20)")
    ax.set_title("Potential Shortcut Feature Association with Class (Cramér's V)", fontweight="bold")
    ax.set_xlabel("Bias-Corrected Cramér's V (0 = independent, 1 = perfect shortcut)")
    ax.set_xlim(0, max(sc_vals) * 1.18)
    ax.legend(loc="lower right", fontsize=8.5)
    out = PLOTS_DIR / "03_shortcut_feature_cramers_v.png"
    fig.savefig(out)
    plt.close(fig)
    saved_plots.append(str(out.relative_to(BACKEND_DIR)))

    # 4. Canonical conflicts breakdown (2-panel figure)
    pair_counts = collision_audit["cross_label_conflicts"]["label_pair_counts"]
    fmt_diffs = collision_audit["cross_label_conflicts"]["formatting_differences"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    pair_items = sorted(pair_counts.items(), key=lambda kv: kv[1])
    ax1.barh([k for k, _ in pair_items], [v for _, v in pair_items], color="#7A3B69")
    for i, (_, v) in enumerate(pair_items):
        ax1.text(v + max(pair_counts.values()) * 0.02, i, f"{v:,}", va="center", fontsize=8.5)
    ax1.set_title("Canonical Cross-Label Conflicts by Class Pair", fontweight="bold")
    ax1.set_xlabel("Number of Conflicting Canonical URLs")
    ax1.set_xlim(0, max(pair_counts.values()) * 1.22)

    diff_labels = ["scheme_diff", "trailing_slash_diff", "www_diff", "case_diff"]
    diff_vals = [fmt_diffs[k] for k in diff_labels]
    diff_pretty = ["Scheme\n(http/https/none)", "Trailing\nSlash ('/')", "Leading\n'www.'", "Letter\nCase"]
    bars = ax2.bar(diff_pretty, diff_vals, color="#2E86AB", edgecolor="white")
    for bar, v in zip(bars, diff_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(diff_vals) * 0.02,
            f"{v:,}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax2.set_title("Formatting Differences Inside Conflicting Groups", fontweight="bold")
    ax2.set_ylabel("Conflicting Canonical URLs (not mutually exclusive)")
    ax2.set_ylim(0, max(diff_vals) * 1.18)

    fig.tight_layout()
    out = PLOTS_DIR / "04_canonical_conflicts_breakdown.png"
    fig.savefig(out)
    plt.close(fig)
    saved_plots.append(str(out.relative_to(BACKEND_DIR)))

    # 5. URL length distribution (capped at 99th percentile for readability)
    cap = float(df["url_length"].quantile(0.99))
    plot_df = df[["type", "url_length"]].copy()
    plot_df["url_length_capped"] = plot_df["url_length"].clip(upper=cap)
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    sns.boxplot(
        data=plot_df,
        x="type",
        y="url_length_capped",
        order=CLASS_ORDER,
        palette=CLASS_COLORS,
        hue="type",
        legend=False,
        showfliers=False,
        ax=ax,
    )
    ax.set_title(f"URL Length Distribution by Class (capped at p99 = {int(cap)} chars)", fontweight="bold")
    ax.set_xlabel("Class")
    ax.set_ylabel("URL Length (characters)")
    out = PLOTS_DIR / "05_url_length_distribution.png"
    fig.savefig(out)
    plt.close(fig)
    saved_plots.append(str(out.relative_to(BACKEND_DIR)))

    # 6. Near-duplicates & conflict rows by class
    same_excess = collision_audit["same_label_near_duplicates"]["excess_rows_by_class"]
    conflict_rows = collision_audit["cross_label_conflicts"]["rows_by_class"]
    x = np.arange(len(CLASS_ORDER))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    b1 = ax.bar(
        x - width / 2,
        [same_excess[c] for c in CLASS_ORDER],
        width,
        label="Same-label near-duplicate excess rows",
        color="#2E86AB",
    )
    b2 = ax.bar(
        x + width / 2,
        [conflict_rows[c] for c in CLASS_ORDER],
        width,
        label="Cross-label conflicting rows",
        color="#D7263D",
    )
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        if h > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 40,
                f"{int(h):,}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_ORDER)
    ax.set_title("Canonical Near-Duplicates & Conflict Rows by Class", fontweight="bold")
    ax.set_ylabel("Number of Rows")
    ax.legend()
    out = PLOTS_DIR / "06_near_duplicates_by_class.png"
    fig.savefig(out)
    plt.close(fig)
    saved_plots.append(str(out.relative_to(BACKEND_DIR)))

    return saved_plots


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_audit() -> None:
    print("=" * 68)
    print("MALICIOUS URL DETECTION - DATASET BIAS & LEAKAGE AUDIT")
    print("=" * 68)

    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {CLEANED_DATA_PATH}. Run ml/preprocess.py first."
        )

    print(f"\n[1/5] Loading cleaned dataset (read-only): {CLEANED_DATA_PATH}")
    df = pd.read_csv(CLEANED_DATA_PATH, low_memory=False)
    print(f"      Loaded {len(df):,} rows across {df['type'].nunique()} classes.")

    # Add temporary derived audit columns (in memory only)
    df["canonical_url"] = canonicalize_urls(df["url"])
    df["scheme"] = extract_scheme(df["url"])
    df["has_scheme"] = df["scheme"].isin(["http://", "https://"])
    df["has_www"] = (
        df["url"]
        .str.lower()
        .str.replace(r"^https?://", "", regex=True)
        .str.startswith("www.")
    )
    df["has_trailing_slash"] = df["url"].str.endswith("/")
    df["has_query"] = df["url"].str.contains(r"\?", regex=True)
    df["has_uppercase"] = df["url"].str.contains(r"[A-Z]", regex=True)
    df["has_port"] = df["url"].str.contains(r"^[a-zA-Z]+://[^/]+:\d+", regex=True)
    df["hostname"] = extract_hostname(df["url"])
    df["is_ipv4_host"] = df["hostname"].str.match(r"^\d{1,3}(\.\d{1,3}){3}$")
    df["url_length"] = df["url"].str.len()

    print("\n[2/5] Auditing canonical URL collisions & near-duplicates...")
    collision_audit = audit_canonical_collisions_and_duplicates(df)
    cc = collision_audit["cross_label_conflicts"]
    sd = collision_audit["same_label_near_duplicates"]
    print(f"      Canonical unique URLs             : {collision_audit['unique_canonical_urls']:,}")
    print(f"      Total excess near-duplicate rows  : {collision_audit['total_excess_near_duplicate_rows']:,}")
    print(f"      Cross-label conflicting URLs      : {cc['unique_canonical_urls']:,} ({cc['total_rows']:,} rows, {cc['pct_of_dataset']:.2f}%)")
    print(f"      Top conflict class pairs          : {dict(list(cc['label_pair_counts'].items())[:5])}")
    print(f"      Formatting diffs in conflicts     : {cc['formatting_differences']}")
    print(f"      Same-label near-duplicate groups  : {sd['unique_canonical_urls']:,} ({sd['excess_rows']:,} excess rows)")
    print(f"      Exported conflicting rows CSV     -> {CONFLICTS_CSV_PATH}")

    print("\n[3/5] Auditing URL scheme bias, shortcut features & host overlap...")
    shortcut_audit = audit_scheme_and_shortcuts(df)
    print(f"      Scheme-only majority-class accuracy: {shortcut_audit['scheme_only_majority_accuracy_pct']:.2f}%")
    print("      Shortcut Cramér's V ranking:")
    for feat, info in sorted(
        shortcut_audit["shortcut_feature_associations"].items(),
        key=lambda kv: kv[1]["cramers_v"],
        reverse=True,
    ):
        print(f"        - {feat:<20}: V = {info['cramers_v']:.4f}  ({info['description']})")
    ha = shortcut_audit["hostname_audit"]
    print(
        f"      Unique hostnames: {ha['unique_hostnames_total']:,} | "
        f"Multi-class hostnames: {ha['hostnames_appearing_in_multiple_classes']:,} "
        f"({ha['pct_multi_class_hostnames']:.2f}%)"
    )

    print("\n[4/5] Generating visualizations...")
    saved_plots = generate_plots(df, collision_audit, shortcut_audit)
    for p in saved_plots:
        print(f"      Saved plot -> {p}")

    print("\n[5/5] Saving JSON audit report...")
    recommendation = build_splitting_recommendation(collision_audit, shortcut_audit)
    report: dict[str, Any] = {
        "input_file": str(CLEANED_DATA_PATH.relative_to(BACKEND_DIR)),
        "dataset_modified": False,
        "conflicts_csv": str(CONFLICTS_CSV_PATH.relative_to(BACKEND_DIR)),
        "plots_generated": saved_plots,
        "canonical_collisions_and_duplicates": collision_audit,
        "scheme_and_shortcut_bias": shortcut_audit,
        "splitting_recommendation": recommendation,
    }
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    with REPORT_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"      Saved audit report -> {REPORT_JSON_PATH}")

    print("\n" + "=" * 68)
    print("AUDIT COMPLETE (cleaned_urls.csv and raw data untouched).")
    print("=" * 68)


if __name__ == "__main__":
    try:
        run_audit()
    except Exception as exc:
        print(f"\n[ERROR] Audit failed: {exc}", file=sys.stderr)
        sys.exit(1)
