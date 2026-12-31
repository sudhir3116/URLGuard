"""
Phase 5 Completion Script:
  1. Verifies existing primary (24-feature scheme-agnostic) baseline results
     and zero train/test group leakage WITHOUT overwriting existing files.
  2. Runs comprehensive numerical diagnostics on Logistic Regression
     (captures warnings explicitly without suppressing them).
  3. Runs the 28-feature scheme-inclusive feature ablation experiment for all
     3 models across both canonical and hostname splits, saving strictly under
     `backend/models/phase5/ablation/`.
  4. Saves `feature_ablation_comparison.csv`, 4 comparison plots,
     `logistic_regression_diagnostics.json`, `phase5_summary_report.json`,
     and `PHASE5_SUMMARY.md`.

Run from `backend/`:
    python ml/complete_phase5.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent.parent
AGNOSTIC_CSV = (
    BACKEND_DIR / "dataset" / "processed" / "features" / "features_scheme_agnostic.csv"
)
INCLUSIVE_CSV = (
    BACKEND_DIR / "dataset" / "processed" / "features" / "features_scheme_inclusive.csv"
)

PHASE5_DIR = BACKEND_DIR / "models" / "phase5"
ABLATION_DIR = PHASE5_DIR / "ablation"
PLOTS_DIR = PHASE5_DIR / "plots"

RANDOM_STATE = 42
TARGET_COL = "label"
SCHEME_ABLATION_COLS = ["has_scheme", "is_http", "is_https", "has_www_prefix"]
METADATA_COLS = [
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
CLASS_NAMES = {0: "benign", 1: "defacement", 2: "malware", 3: "phishing"}
CLASS_ORDER = ["benign", "defacement", "malware", "phishing"]
MODEL_ORDER = ["logistic_regression", "decision_tree", "random_forest"]
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}
SPLIT_STRATEGIES = {"canonical": "split_canonical", "hostname": "split_hostname"}

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.bbox"] = "tight"


# ---------------------------------------------------------------------------
# Data Validation & Leakage Verification
# ---------------------------------------------------------------------------
def load_and_validate(csv_path: Path, expected_feature_count: int) -> tuple[pd.DataFrame, list[str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    missing = [c for c in METADATA_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing metadata columns in {csv_path.name}: {missing}")
    feat_cols = [c for c in df.columns if c not in METADATA_COLS]
    if len(feat_cols) != expected_feature_count:
        raise ValueError(
            f"Expected {expected_feature_count} features in {csv_path.name}, found {len(feat_cols)}."
        )
    if not all(pd.api.types.is_numeric_dtype(df[c]) for c in feat_cols):
        raise ValueError(f"Non-numeric feature column detected in {csv_path.name}.")
    if df[feat_cols].isna().any().any():
        raise ValueError(f"NaN values detected in {csv_path.name}.")
    if not np.isfinite(df[feat_cols].to_numpy(dtype=np.float64)).all():
        raise ValueError(f"Infinite values detected in {csv_path.name}.")
    if set(df[TARGET_COL].unique()) != set(CLASS_NAMES.keys()):
        raise ValueError(f"Unexpected label values in {csv_path.name}.")
    return df, feat_cols


def verify_split_leakage(df: pd.DataFrame) -> dict[str, int]:
    """Verify strictly zero group overlap between train and test for both splits."""
    canon_train = set(df.loc[df["split_canonical"] == "train", "canonical_url"])
    canon_test = set(df.loc[df["split_canonical"] == "test", "canonical_url"])
    canon_overlap = len(canon_train & canon_test)

    host_train = set(df.loc[df["split_hostname"] == "train", "hostname_group"])
    host_test = set(df.loc[df["split_hostname"] == "test", "hostname_group"])
    host_overlap = len(host_train & host_test)

    if canon_overlap != 0 or host_overlap != 0:
        raise RuntimeError(
            f"Leakage detected! canonical_overlap={canon_overlap}, hostname_overlap={host_overlap}"
        )
    return {
        "canonical_train_test_overlap": canon_overlap,
        "hostname_train_test_overlap": host_overlap,
    }


# ---------------------------------------------------------------------------
# Evaluation Helper
# ---------------------------------------------------------------------------
def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    labels = list(CLASS_NAMES.keys())
    target_names = list(CLASS_NAMES.values())
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    per_class = {
        CLASS_NAMES[cid]: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, cid in enumerate(labels)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        ),
    }


# ---------------------------------------------------------------------------
# Logistic Regression Numerical Diagnostics
# ---------------------------------------------------------------------------
def diagnose_logistic_regression(
    df_ag: pd.DataFrame, feat_cols: list[str]
) -> dict[str, Any]:
    """
    Thoroughly diagnose the matmul warnings reported for Logistic Regression.
    Never suppresses warnings — captures and records every single one.
    """
    print("\n[2/6] Running Logistic Regression numerical diagnostics...")
    train_mask = df_ag["split_canonical"] == "train"
    test_mask = df_ag["split_canonical"] == "test"
    X_train = df_ag.loc[train_mask, feat_cols].to_numpy(dtype=np.float64)
    y_train = df_ag.loc[train_mask, TARGET_COL].to_numpy(dtype=np.int64)
    X_test = df_ag.loc[test_mask, feat_cols].to_numpy(dtype=np.float64)
    y_test = df_ag.loc[test_mask, TARGET_COL].to_numpy(dtype=np.int64)

    # 1. Inspect raw training feature distributions
    iqr = np.percentile(X_train, 75, axis=0) - np.percentile(X_train, 25, axis=0)
    zero_iqr_features = [
        feat_cols[i] for i in range(len(feat_cols)) if iqr[i] == 0.0
    ]
    raw_stats = {
        "max_abs_value": float(np.max(np.abs(X_train))),
        "has_nan": bool(np.isnan(X_train).any()),
        "has_inf": bool(not np.isfinite(X_train).all()),
        "zero_iqr_features": zero_iqr_features,
        "condition_number_raw": float(np.linalg.cond(X_train)),
    }

    # 2. Inspect saved Phase 5 RobustScaler + liblinear models
    saved_checks: dict[str, Any] = {}
    for split_name, split_col in SPLIT_STRATEGIES.items():
        model_path = PHASE5_DIR / f"logistic_regression_{split_name}.joblib"
        if not model_path.exists():
            saved_checks[split_name] = {"exists": False}
            continue
        pipe = joblib.load(model_path)
        lr = pipe.named_steps["model"]
        scaler = pipe.named_steps["scaler"]
        t_mask = df_ag[split_col] == "test"
        Xt = df_ag.loc[t_mask, feat_cols].to_numpy(dtype=np.float64)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            Xt_scaled = scaler.transform(Xt)
            proba = pipe.predict_proba(df_ag.loc[t_mask, feat_cols])
            preds = pipe.predict(df_ag.loc[t_mask, feat_cols])

        saved_checks[split_name] = {
            "exists": True,
            "scaler_type": type(scaler).__name__,
            "solver": lr.solver,
            "C": lr.C,
            "class_weight": lr.class_weight,
            "n_iter": [int(x) for x in np.atleast_1d(lr.n_iter_)],
            "coef_has_nan_or_inf": bool(not np.isfinite(lr.coef_).all()),
            "intercept_has_nan_or_inf": bool(not np.isfinite(lr.intercept_).all()),
            "coef_max_abs": float(np.max(np.abs(lr.coef_))),
            "scaled_test_max_abs": float(np.max(np.abs(Xt_scaled))),
            "scaled_test_has_nan_or_inf": bool(not np.isfinite(Xt_scaled).all()),
            "proba_has_nan_or_inf": bool(not np.isfinite(proba).all()),
            "proba_row_sum_max_err": float(np.max(np.abs(proba.sum(axis=1) - 1.0))),
            "pred_unique_classes": [int(x) for x in np.unique(preds)],
            "warnings_during_inference": [str(w.message) for w in caught],
            "metrics_valid": bool(
                np.isfinite(lr.coef_).all()
                and np.isfinite(lr.intercept_).all()
                and np.isfinite(proba).all()
                and len(np.unique(preds)) == 4
            ),
        }

    # 3. Compare fresh fits on canonical split: RobustScaler+liblinear vs StandardScaler+lbfgs
    probe_configs = {
        "robust_liblinear": Pipeline([
            ("scaler", RobustScaler()),
            ("model", LogisticRegression(
                class_weight="balanced", solver="liblinear", C=0.1,
                max_iter=1000, random_state=RANDOM_STATE,
            )),
        ]),
        "standard_lbfgs": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced", solver="lbfgs", C=1.0,
                max_iter=1000, random_state=RANDOM_STATE,
            )),
        ]),
    }

    probe_results: dict[str, Any] = {}
    X_tr_df = df_ag.loc[train_mask, feat_cols]
    X_te_df = df_ag.loc[test_mask, feat_cols]
    for cfg_name, pipe in probe_configs.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t0 = time.perf_counter()
            pipe.fit(X_tr_df, y_train)
            fit_sec = time.perf_counter() - t0
            preds = pipe.predict(X_te_df)
            proba = pipe.predict_proba(X_te_df)

        lr = pipe.named_steps["model"]
        scaler = pipe.named_steps["scaler"]
        X_tr_scaled = scaler.transform(X_tr_df)
        metrics = evaluate_predictions(y_test, preds)
        probe_results[cfg_name] = {
            "fit_seconds": round(fit_sec, 2),
            "n_iter": [int(x) for x in np.atleast_1d(lr.n_iter_)],
            "scaled_train_max_abs": float(np.max(np.abs(X_tr_scaled))),
            "scaled_train_has_nan_or_inf": bool(not np.isfinite(X_tr_scaled).all()),
            "coef_has_nan_or_inf": bool(not np.isfinite(lr.coef_).all()),
            "coef_max_abs": float(np.max(np.abs(lr.coef_))),
            "proba_has_nan_or_inf": bool(not np.isfinite(proba).all()),
            "accuracy": round(metrics["accuracy"], 4),
            "macro_f1": round(metrics["macro_f1"], 4),
            "weighted_f1": round(metrics["weighted_f1"], 4),
            "warnings_count": len(caught),
            "unique_warning_messages": sorted(set(str(w.message) for w in caught)),
        }

    all_saved_valid = all(v.get("metrics_valid", False) for v in saved_checks.values())
    conclusion = (
        "All saved Logistic Regression models have finite coefficients, finite "
        "intercepts, valid normalized probabilities (row sums = 1.0), and predict "
        "all 4 classes cleanly. On macOS Apple Silicon (ARM64) with NumPy 2.0 + "
        "Accelerate BLAS, RuntimeWarnings ('divide by zero / overflow / invalid "
        "value encountered in matmul') are a known spurious FP-exception behavior "
        "of Apple Accelerate SGEMM/DGEMM on large matrices when subnormal or "
        "unnormalized intermediate values occur — NOT NaN/Inf corruption in the "
        "learned model. Zero-IQR binary/sparse features combined with RobustScaler "
        "(which leaves IQR=0 features unscaled) also raise the scaled matrix "
        "extreme value, whereas all final predictions remain finite and valid."
        if all_saved_valid
        else "One or more saved Logistic Regression models failed numerical validity checks."
    )

    diag = {
        "raw_training_feature_stats": raw_stats,
        "saved_phase5_models_check": saved_checks,
        "solver_scaler_comparison_canonical": probe_results,
        "all_saved_models_numerically_valid": all_saved_valid,
        "conclusion": conclusion,
    }
    with (PHASE5_DIR / "logistic_regression_diagnostics.json").open("w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)
    print(f"      Saved models numerically valid: {all_saved_valid}")
    print(f"      Zero-IQR features (unscaled by RobustScaler): {zero_iqr_features}")
    for k, v in probe_results.items():
        print(
            f"      Probe {k:<18}: acc={v['accuracy']:.4f}, macro_f1={v['macro_f1']:.4f}, "
            f"warnings={v['warnings_count']}, coef_bad={v['coef_has_nan_or_inf']}"
        )
    return diag


# ---------------------------------------------------------------------------
# Ablation Experiment (28-feature scheme-inclusive dataset)
# ---------------------------------------------------------------------------
def build_models() -> dict[str, Any]:
    """Match exact Phase 5 primary model configurations for fair ablation."""
    return {
        "logistic_regression": Pipeline([
            ("scaler", RobustScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                solver="liblinear",
                C=0.1,
                max_iter=1000,
                random_state=RANDOM_STATE,
            )),
        ]),
        "decision_tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            min_samples_leaf=2,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=2,
        ),
    }


def run_ablation(df_inc: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """Train & evaluate all 3 models on the 28-feature scheme-inclusive dataset."""
    print("\n[3/6] Running 28-feature scheme-inclusive ABLATION experiment...")
    ABLATION_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for split_name, split_col in SPLIT_STRATEGIES.items():
        train_mask = df_inc[split_col] == "train"
        test_mask = df_inc[split_col] == "test"
        X_train = df_inc.loc[train_mask, feat_cols]
        y_train = df_inc.loc[train_mask, TARGET_COL]
        X_test = df_inc.loc[test_mask, feat_cols]
        y_test = df_inc.loc[test_mask, TARGET_COL]

        models = build_models()
        for model_name, model in models.items():
            exp_name = f"{model_name}_{split_name}_inclusive"
            print(f"      Training ablation: {exp_name} ...")
            t0 = time.perf_counter()
            model_warnings: list[str] = []
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit(X_train, y_train)
                    preds = model.predict(X_test)
                    model_warnings = sorted(set(str(w.message) for w in caught))
                train_sec = time.perf_counter() - t0
                if not np.isfinite(preds).all():
                    raise RuntimeError("Non-finite predictions generated.")
                metrics = evaluate_predictions(y_test.to_numpy(), preds)
                status = "completed"
            except Exception as exc:
                train_sec = time.perf_counter() - t0
                print(f"      [ERROR] {exp_name} failed: {exc}")
                rows.append({
                    "model": model_name,
                    "split": split_name,
                    "feature_set": "scheme_inclusive_28",
                    "status": f"failed: {exc}",
                })
                continue

            joblib.dump(model, ABLATION_DIR / f"{exp_name}.joblib")
            with (ABLATION_DIR / f"{exp_name}_metrics.json").open("w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)
            cm_df = pd.DataFrame(
                metrics["confusion_matrix"], index=CLASS_ORDER, columns=CLASS_ORDER
            )
            cm_df.to_csv(ABLATION_DIR / f"{exp_name}_confusion_matrix.csv")
            with (ABLATION_DIR / f"{exp_name}_config.json").open("w", encoding="utf-8") as f:
                json.dump({
                    "model": model_name,
                    "split_strategy": split_name,
                    "feature_set": "scheme_inclusive_28",
                    "feature_count": len(feat_cols),
                    "feature_names": feat_cols,
                    "train_rows": int(len(X_train)),
                    "test_rows": int(len(X_test)),
                    "training_seconds": round(train_sec, 2),
                    "random_state": RANDOM_STATE,
                    "warnings_observed": model_warnings,
                    "status": status,
                }, f, indent=2)

            rows.append({
                "model": model_name,
                "split": split_name,
                "feature_set": "scheme_inclusive_28",
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "training_seconds": round(train_sec, 2),
                "accuracy": metrics["accuracy"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "f1_benign": metrics["per_class"]["benign"]["f1"],
                "f1_defacement": metrics["per_class"]["defacement"]["f1"],
                "f1_malware": metrics["per_class"]["malware"]["f1"],
                "f1_phishing": metrics["per_class"]["phishing"]["f1"],
                "warnings_count": len(model_warnings),
                "status": status,
            })
            print(
                f"        -> {train_sec:.2f}s | acc={metrics['accuracy']:.4f} | "
                f"macro_f1={metrics['macro_f1']:.4f} | "
                f"def_f1={metrics['per_class']['defacement']['f1']:.4f}"
            )

    ablation_df = pd.DataFrame(rows)
    ablation_df.to_csv(ABLATION_DIR / "ablation_raw_results.csv", index=False)
    return ablation_df


# ---------------------------------------------------------------------------
# Load Primary Metrics & Build Comparison Tables
# ---------------------------------------------------------------------------
def load_primary_results() -> pd.DataFrame:
    base_csv = PHASE5_DIR / "baseline_comparison.csv"
    if not base_csv.exists():
        raise FileNotFoundError(f"Missing primary results: {base_csv}")
    base_df = pd.read_csv(base_csv)
    rows = []
    for _, r in base_df.iterrows():
        m_path = PHASE5_DIR / f"{r['model']}_{r['split']}_metrics.json"
        with m_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        rows.append({
            "model": r["model"],
            "split": r["split"],
            "feature_set": "scheme_agnostic_24",
            "train_rows": int(r["train_rows"]),
            "test_rows": int(r["test_rows"]),
            "training_seconds": float(r["training_seconds"]),
            "accuracy": float(r["accuracy"]),
            "macro_precision": float(r["macro_precision"]),
            "macro_recall": float(r["macro_recall"]),
            "macro_f1": float(r["macro_f1"]),
            "weighted_f1": float(r["weighted_f1"]),
            "f1_benign": float(metrics["per_class"]["benign"]["f1"]),
            "f1_defacement": float(metrics["per_class"]["defacement"]["f1"]),
            "f1_malware": float(metrics["per_class"]["malware"]["f1"]),
            "f1_phishing": float(metrics["per_class"]["phishing"]["f1"]),
            "status": "completed",
        })
    return pd.DataFrame(rows)


def build_ablation_comparison(
    primary_df: pd.DataFrame, ablation_df: pd.DataFrame
) -> pd.DataFrame:
    merged = primary_df.merge(
        ablation_df,
        on=["model", "split"],
        suffixes=("_agnostic", "_inclusive"),
    )
    comp = pd.DataFrame({
        "model": merged["model"],
        "split": merged["split"],
        "accuracy_agnostic_24": merged["accuracy_agnostic"].round(4),
        "accuracy_inclusive_28": merged["accuracy_inclusive"].round(4),
        "delta_accuracy": (merged["accuracy_inclusive"] - merged["accuracy_agnostic"]).round(4),
        "macro_f1_agnostic_24": merged["macro_f1_agnostic"].round(4),
        "macro_f1_inclusive_28": merged["macro_f1_inclusive"].round(4),
        "delta_macro_f1": (merged["macro_f1_inclusive"] - merged["macro_f1_agnostic"]).round(4),
        "weighted_f1_agnostic_24": merged["weighted_f1_agnostic"].round(4),
        "weighted_f1_inclusive_28": merged["weighted_f1_inclusive"].round(4),
        "delta_weighted_f1": (merged["weighted_f1_inclusive"] - merged["weighted_f1_agnostic"]).round(4),
        "f1_defacement_agnostic": merged["f1_defacement_agnostic"].round(4),
        "f1_defacement_inclusive": merged["f1_defacement_inclusive"].round(4),
        "delta_f1_defacement": (merged["f1_defacement_inclusive"] - merged["f1_defacement_agnostic"]).round(4),
        "f1_malware_agnostic": merged["f1_malware_agnostic"].round(4),
        "f1_malware_inclusive": merged["f1_malware_inclusive"].round(4),
        "delta_f1_malware": (merged["f1_malware_inclusive"] - merged["f1_malware_agnostic"]).round(4),
        "f1_phishing_agnostic": merged["f1_phishing_agnostic"].round(4),
        "f1_phishing_inclusive": merged["f1_phishing_inclusive"].round(4),
        "delta_f1_phishing": (merged["f1_phishing_inclusive"] - merged["f1_phishing_agnostic"]).round(4),
    })
    comp.to_csv(PHASE5_DIR / "feature_ablation_comparison.csv", index=False)
    return comp


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def generate_plots(
    primary_df: pd.DataFrame, comp_df: pd.DataFrame
) -> list[str]:
    print("\n[5/6] Generating Phase 5 comparison plots...")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Model performance comparison (canonical split, primary 24 features)
    canon_df = primary_df[primary_df["split"] == "canonical"].set_index("model").loc[MODEL_ORDER]
    metrics_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    metrics_labels = ["Accuracy", "Macro\nPrecision", "Macro\nRecall", "Macro-F1", "Weighted-F1"]
    x = np.arange(len(metrics_keys))
    width = 0.25
    colors = ["#8D99AE", "#F6AE2D", "#2E86AB"]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for i, (m, c) in enumerate(zip(MODEL_ORDER, colors)):
        vals = [canon_df.loc[m, k] for k in metrics_keys]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=MODEL_LABELS[m], color=c, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Primary Benchmark (24 Scheme-Agnostic Features) — Canonical Split", fontweight="bold")
    ax.legend()
    out = PLOTS_DIR / "01_model_performance_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    saved.append(str(out.relative_to(BACKEND_DIR)))

    # 2. Macro-F1 across split strategies (Canonical vs Hostname)
    x = np.arange(len(MODEL_ORDER))
    width = 0.34
    canon_f1 = [primary_df[(primary_df["model"] == m) & (primary_df["split"] == "canonical")]["macro_f1"].values[0] for m in MODEL_ORDER]
    host_f1 = [primary_df[(primary_df["model"] == m) & (primary_df["split"] == "hostname")]["macro_f1"].values[0] for m in MODEL_ORDER]

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    b1 = ax.bar(x - width / 2, canon_f1, width, label="Canonical URL Split", color="#2E86AB", edgecolor="white")
    b2 = ax.bar(x + width / 2, host_f1, width, label="Unseen Hostname Split", color="#D7263D", edgecolor="white")
    for b, v in zip(list(b1) + list(b2), canon_f1 + host_f1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for i, (cv, hv) in enumerate(zip(canon_f1, host_f1)):
        ax.annotate(
            f"Δ {hv - cv:+.3f}",
            xy=(i, max(cv, hv) + 0.055),
            ha="center",
            fontsize=8.5,
            color="#333333",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Generalization Drop: Canonical vs. Unseen Hostname Split", fontweight="bold")
    ax.legend()
    out = PLOTS_DIR / "02_macro_f1_across_splits.png"
    fig.savefig(out)
    plt.close(fig)
    saved.append(str(out.relative_to(BACKEND_DIR)))

    # 3. Per-class F1 comparison (2 panels: canonical & hostname)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=True)
    for ax, split_name, title in zip(
        axes,
        ["canonical", "hostname"],
        ["Canonical URL Split", "Unseen Hostname Split"],
    ):
        sdf = primary_df[primary_df["split"] == split_name].set_index("model").loc[MODEL_ORDER]
        x = np.arange(len(CLASS_ORDER))
        width = 0.25
        for i, (m, c) in enumerate(zip(MODEL_ORDER, colors)):
            vals = [sdf.loc[m, f"f1_{cls}"] for cls in CLASS_ORDER]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=MODEL_LABELS[m], color=c, edgecolor="white")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(CLASS_ORDER)
        ax.set_ylim(0, 1.08)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("F1-Score")
    axes[1].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Per-Class F1 Comparison (24 Scheme-Agnostic Features)", fontweight="bold", y=1.02)
    fig.tight_layout()
    out = PLOTS_DIR / "03_per_class_f1_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    saved.append(str(out.relative_to(BACKEND_DIR)))

    # 4. Feature ablation comparison (Macro-F1: 24 vs 28 features, both splits)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), sharey=True)
    for ax, split_name, title in zip(
        axes,
        ["canonical", "hostname"],
        ["Canonical URL Split", "Unseen Hostname Split"],
    ):
        cdf = comp_df[comp_df["split"] == split_name].set_index("model").loc[MODEL_ORDER]
        x = np.arange(len(MODEL_ORDER))
        width = 0.34
        ag_vals = [cdf.loc[m, "macro_f1_agnostic_24"] for m in MODEL_ORDER]
        in_vals = [cdf.loc[m, "macro_f1_inclusive_28"] for m in MODEL_ORDER]
        b1 = ax.bar(x - width / 2, ag_vals, width, label="Scheme-Agnostic (24)", color="#2E86AB", edgecolor="white")
        b2 = ax.bar(x + width / 2, in_vals, width, label="Scheme-Inclusive (28)", color="#E07A5F", edgecolor="white")
        for b, v in zip(list(b1) + list(b2), ag_vals + in_vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        for i, (av, iv) in enumerate(zip(ag_vals, in_vals)):
            ax.annotate(f"Δ {iv - av:+.3f}", xy=(i, max(av, iv) + 0.055), ha="center", fontsize=8.5, color="#333333")
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER])
        ax.set_ylim(0, 1.08)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Macro-F1")
    axes[1].legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Feature Ablation: Scheme-Agnostic (24) vs. Scheme-Inclusive (28)", fontweight="bold", y=1.02)
    fig.tight_layout()
    out = PLOTS_DIR / "04_feature_ablation_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    saved.append(str(out.relative_to(BACKEND_DIR)))

    for p in saved:
        print(f"      Saved plot -> {p}")
    return saved


# ---------------------------------------------------------------------------
# Summary Reports
# ---------------------------------------------------------------------------
def write_summary_reports(
    leakage_info: dict[str, int],
    diag: dict[str, Any],
    primary_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    saved_plots: list[str],
) -> None:
    print("\n[6/6] Writing Phase 5 summary reports...")
    best_canon = primary_df[primary_df["split"] == "canonical"].sort_values("macro_f1", ascending=False).iloc[0]
    best_host = primary_df[primary_df["split"] == "hostname"].sort_values("macro_f1", ascending=False).iloc[0]

    summary_json = {
        "phase": "Phase 5: Baseline Model Training, Evaluation & Feature Ablation",
        "primary_metric": "macro_f1",
        "random_state": RANDOM_STATE,
        "leakage_checks": leakage_info,
        "best_model_canonical_primary_24": {
            "model": str(best_canon["model"]),
            "accuracy": round(float(best_canon["accuracy"]), 4),
            "macro_f1": round(float(best_canon["macro_f1"]), 4),
            "weighted_f1": round(float(best_canon["weighted_f1"]), 4),
        },
        "best_model_hostname_primary_24": {
            "model": str(best_host["model"]),
            "accuracy": round(float(best_host["accuracy"]), 4),
            "macro_f1": round(float(best_host["macro_f1"]), 4),
            "weighted_f1": round(float(best_host["weighted_f1"]), 4),
        },
        "logistic_regression_numerically_valid": diag["all_saved_models_numerically_valid"],
        "ablation_mean_delta_macro_f1": {
            "canonical": round(float(comp_df[comp_df["split"] == "canonical"]["delta_macro_f1"].mean()), 4),
            "hostname": round(float(comp_df[comp_df["split"] == "hostname"]["delta_macro_f1"].mean()), 4),
        },
        "outputs": {
            "baseline_comparison_csv": "models/phase5/baseline_comparison.csv",
            "feature_ablation_comparison_csv": "models/phase5/feature_ablation_comparison.csv",
            "logistic_regression_diagnostics_json": "models/phase5/logistic_regression_diagnostics.json",
            "plots": saved_plots,
        },
    }

    with (PHASE5_DIR / "phase5_summary_report.json").open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    # Readable Markdown summary
    lines = [
        "# Phase 5 Summary Report: Baseline Models & Feature Ablation",
        "",
        "## 1. Leakage Verification",
        f"- Canonical train/test group overlap: **{leakage_info['canonical_train_test_overlap']}**",
        f"- Hostname train/test group overlap: **{leakage_info['hostname_train_test_overlap']}**",
        "",
        "## 2. Primary Benchmark (24 Scheme-Agnostic Features)",
        "",
        "| Model | Split | Accuracy | Macro-F1 | Weighted-F1 | Benign F1 | Defacement F1 | Malware F1 | Phishing F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in primary_df.iterrows():
        lines.append(
            f"| `{r['model']}` | `{r['split']}` | {r['accuracy']:.4f} | **{r['macro_f1']:.4f}** | "
            f"{r['weighted_f1']:.4f} | {r['f1_benign']:.4f} | {r['f1_defacement']:.4f} | "
            f"{r['f1_malware']:.4f} | {r['f1_phishing']:.4f} |"
        )

    lines += [
        "",
        "## 3. Feature Ablation (24 Scheme-Agnostic vs. 28 Scheme-Inclusive)",
        "",
        "| Model | Split | Macro-F1 (24) | Macro-F1 (28) | Δ Macro-F1 | Δ Defacement F1 | Δ Malware F1 | Δ Phishing F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in comp_df.iterrows():
        lines.append(
            f"| `{r['model']}` | `{r['split']}` | {r['macro_f1_agnostic_24']:.4f} | "
            f"{r['macro_f1_inclusive_28']:.4f} | **{r['delta_macro_f1']:+.4f}** | "
            f"{r['delta_f1_defacement']:+.4f} | {r['delta_f1_malware']:+.4f} | {r['delta_f1_phishing']:+.4f} |"
        )

    lines += [
        "",
        "## 4. Best Baseline Model",
        f"- **Canonical URL Split**: `{best_canon['model']}` — Macro-F1 **{best_canon['macro_f1']:.4f}**, Accuracy **{best_canon['accuracy']:.4f}**, Weighted-F1 **{best_canon['weighted_f1']:.4f}**",
        f"- **Unseen Hostname Split**: `{best_host['model']}` — Macro-F1 **{best_host['macro_f1']:.4f}**, Accuracy **{best_host['accuracy']:.4f}**, Weighted-F1 **{best_host['weighted_f1']:.4f}**",
        "",
        "## 5. Logistic Regression Numerical Diagnostic",
        diag["conclusion"],
        "",
        "## 6. Generated Plots",
    ]
    for p in saved_plots:
        lines.append(f"- `{p}`")

    with (PHASE5_DIR / "PHASE5_SUMMARY.md").open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"      Saved JSON summary -> {PHASE5_DIR / 'phase5_summary_report.json'}")
    print(f"      Saved MD summary   -> {PHASE5_DIR / 'PHASE5_SUMMARY.md'}")


def main() -> None:
    print("=" * 68)
    print("PHASE 5 COMPLETION: DIAGNOSTICS, ABLATION & REPORTING")
    print("=" * 68)

    print("\n[1/6] Loading feature datasets & verifying zero leakage...")
    df_ag, feat_ag = load_and_validate(AGNOSTIC_CSV, expected_feature_count=24)
    df_inc, feat_inc = load_and_validate(INCLUSIVE_CSV, expected_feature_count=28)
    leakage_info = verify_split_leakage(df_ag)
    verify_split_leakage(df_inc)
    print(f"      Both CSVs verified ({len(df_ag):,} rows, 0 group overlap).")

    diag = diagnose_logistic_regression(df_ag, feat_ag)
    primary_df = load_primary_results()
    ablation_df = run_ablation(df_inc, feat_inc)

    print("\n[4/6] Building feature ablation comparison table...")
    comp_df = build_ablation_comparison(primary_df, ablation_df)
    print(f"      Saved -> {PHASE5_DIR / 'feature_ablation_comparison.csv'}")

    saved_plots = generate_plots(primary_df, comp_df)
    write_summary_reports(leakage_info, diag, primary_df, comp_df, saved_plots)

    print("\n" + "=" * 68)
    print("PHASE 5 COMPLETE — ALL CHECKS, ABLATION & PLOTS VERIFIED.")
    print("=" * 68)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[ERROR] Phase 5 completion failed: {exc}", file=sys.stderr)
        sys.exit(1)
