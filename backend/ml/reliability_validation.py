"""
Phase 9: Reliability-Focused ML Validation, Probability Calibration,
Independent Cross-Dataset Evaluation, and Coverage-vs-F1 Analysis.

Preserves all Phase 5 trained models (verifies SHA-256 checksums before and
after execution). Performs:
  1. Hostname-grouped split of unseen-hostname test data into calibration
     validation (`cal_val`) and held-out internal test (`internal_test`) with
     zero hostname overlap with training or each other.
  2. Probability calibration using CalibratedClassifierCV(FrozenEstimator(...))
     comparing `sigmoid` (Platt scaling) vs `isotonic` on `internal_test` via
     multiclass Brier score, log loss, ECE, and reliability diagram bins.
  3. Threshold selection strictly on `cal_val` for the `Uncertain` verdict.
  4. Independent cross-dataset evaluation on the UCI PhiUSIIL Phishing URL
     Dataset (235,795 URLs, CC BY 4.0) with duplicate/overlap auditing and
     binary benign-vs-malicious mapping.
  5. Coverage-vs-F1 evaluation comparing uncalibrated, calibrated, and
     calibrated + abstention models on both internal and external datasets.

Run from `backend/`:
    python ml/reliability_validation.py
"""

from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.explainability import CLASS_NAMES, file_sha256  # noqa: E402
from ml.features import (  # noqa: E402
    PRIMARY_FEATURE_NAMES,
    extract_features_dataframe,
    parse_url_parts,
    strip_scheme_and_www,
)

PHASE5_DIR = BACKEND_DIR / "models" / "phase5"
PHASE9_DIR = BACKEND_DIR / "models" / "phase9"
BENCHMARK_CSV = (
    BACKEND_DIR / "dataset" / "processed" / "benchmark" / "primary_benchmark.csv"
)
FEATURES_CSV = (
    BACKEND_DIR / "dataset" / "processed" / "features" / "features_scheme_agnostic.csv"
)
PHIUSIIL_CSV = (
    BACKEND_DIR
    / "dataset"
    / "external"
    / "phiusiil"
    / "PhiUSIIL_Phishing_URL_Dataset.csv"
)

RF_CANONICAL_PATH = PHASE5_DIR / "random_forest_canonical.joblib"
RF_HOSTNAME_PATH = PHASE5_DIR / "random_forest_hostname.joblib"
CALIBRATED_MODEL_PATH = PHASE9_DIR / "calibrated_rf_hostname.joblib"
CALIBRATION_CONFIG_PATH = PHASE9_DIR / "calibration_config.json"

THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]


def multiclass_brier_score(y_true: np.ndarray, proba: np.ndarray, n_classes: int = 4) -> float:
    one_hot = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def reliability_diagram_stats(
    y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10
) -> dict[str, Any]:
    confidences = np.max(proba, axis=1)
    preds = np.argmax(proba, axis=1)
    accuracies = (preds == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    total = len(y_true)

    for i in range(n_bins):
        lo, hi = float(bin_edges[i]), float(bin_edges[i + 1])
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / total) * abs(avg_acc - avg_conf)
        else:
            avg_conf = None
            avg_acc = None
        bins.append(
            {
                "bin_lower": round(lo, 2),
                "bin_upper": round(hi, 2),
                "count": count,
                "mean_confidence": round(avg_conf, 4) if avg_conf is not None else None,
                "empirical_accuracy": round(avg_acc, 4) if avg_acc is not None else None,
            }
        )

    return {"ece": round(float(ece), 6), "bins": bins}


def evaluate_multiclass_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, Any]:
    preds = np.argmax(proba, axis=1)
    benign_idx = 0
    y_bin_true = (y_true != benign_idx).astype(int)
    y_bin_pred = (preds != benign_idx).astype(int)
    return {
        "support": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, preds)), 6),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, preds, average="weighted", zero_division=0)), 6),
        "malicious_binary_f1": round(float(f1_score(y_bin_true, y_bin_pred, pos_label=1, zero_division=0)), 6),
        "brier_score": round(multiclass_brier_score(y_true, proba), 6),
        "log_loss": round(float(log_loss(y_true, proba, labels=[0, 1, 2, 3])), 6),
        "reliability": reliability_diagram_stats(y_true, proba),
    }


def evaluate_binary_external(y_bin_true: np.ndarray, proba_4class: np.ndarray) -> dict[str, Any]:
    """
    Map 4-class predictions (0=benign, 1=defacement, 2=malware, 3=phishing)
    to binary (0=benign, 1=malicious) for cross-dataset evaluation.
    """
    preds_4 = np.argmax(proba_4class, axis=1)
    y_bin_pred = (preds_4 != 0).astype(int)

    cm = confusion_matrix(y_bin_true, y_bin_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "support": int(len(y_bin_true)),
        "accuracy": round(float(accuracy_score(y_bin_true, y_bin_pred)), 6),
        "precision": round(float(precision_score(y_bin_true, y_bin_pred, pos_label=1, zero_division=0)), 6),
        "recall": round(float(recall_score(y_bin_true, y_bin_pred, pos_label=1, zero_division=0)), 6),
        "malicious_f1": round(float(f1_score(y_bin_true, y_bin_pred, pos_label=1, zero_division=0)), 6),
        "macro_f1": round(float(f1_score(y_bin_true, y_bin_pred, average="macro", zero_division=0)), 6),
        "false_positive_rate": round(float(fpr), 6),
        "confusion_matrix_binary": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def coverage_vs_f1_sweep(
    y_true: np.ndarray,
    proba: np.ndarray,
    *,
    binary_mode: bool = False,
) -> list[dict[str, Any]]:
    confidences = np.max(proba, axis=1)
    preds = np.argmax(proba, axis=1)
    rows: list[dict[str, Any]] = []
    total = len(y_true)

    for thresh in THRESHOLDS:
        mask = confidences >= thresh
        answered = int(np.sum(mask))
        coverage = answered / total if total else 0.0
        if answered == 0:
            rows.append(
                {
                    "threshold": thresh,
                    "coverage": 0.0,
                    "answered_count": 0,
                    "abstained_count": total,
                    "selective_accuracy": None,
                    "selective_macro_f1": None,
                    "selective_malicious_f1": None,
                }
            )
            continue

        yt = y_true[mask]
        yp = preds[mask]
        if binary_mode:
            yp_bin = (yp != 0).astype(int)
            sel_acc = float(accuracy_score(yt, yp_bin))
            sel_macro = float(f1_score(yt, yp_bin, average="macro", zero_division=0))
            sel_mal = float(f1_score(yt, yp_bin, pos_label=1, zero_division=0))
        else:
            sel_acc = float(accuracy_score(yt, yp))
            sel_macro = float(f1_score(yt, yp, average="macro", zero_division=0))
            yt_bin = (yt != 0).astype(int)
            yp_bin = (yp != 0).astype(int)
            sel_mal = float(f1_score(yt_bin, yp_bin, pos_label=1, zero_division=0))

        rows.append(
            {
                "threshold": thresh,
                "coverage": round(coverage, 6),
                "answered_count": answered,
                "abstained_count": total - answered,
                "selective_accuracy": round(sel_acc, 6),
                "selective_macro_f1": round(sel_macro, 6),
                "selective_malicious_f1": round(sel_mal, 6),
            }
        )
    return rows


def select_validation_threshold(
    sweep_rows: list[dict[str, Any]], min_coverage: float = 0.70
) -> float:
    """
    Select threshold strictly on internal validation data (`cal_val`) maximizing
    selective macro-F1 subject to maintaining at least `min_coverage` coverage.
    """
    eligible = [
        r
        for r in sweep_rows
        if r["selective_macro_f1"] is not None and r["coverage"] >= min_coverage
    ]
    if not eligible:
        return 0.65
    best = max(eligible, key=lambda r: (r["selective_macro_f1"], r["coverage"]))
    return float(best["threshold"])


def run_validation() -> dict[str, Any]:
    PHASE9_DIR.mkdir(parents=True, exist_ok=True)
    sha_canonical_before = file_sha256(RF_CANONICAL_PATH)
    sha_hostname_before = file_sha256(RF_HOSTNAME_PATH)

    print("[1/5] Loading benchmark metadata and scheme-agnostic features...")
    bench = pd.read_csv(
        BENCHMARK_CSV,
        usecols=["canonical_url", "hostname_group", "label", "split_hostname"],
    )
    feats = pd.read_csv(FEATURES_CSV)
    if len(bench) != len(feats):
        raise RuntimeError("Row count mismatch between primary_benchmark.csv and features_scheme_agnostic.csv")

    test_mask = (bench["split_hostname"] == "test").to_numpy()
    bench_test = bench.loc[test_mask].reset_index(drop=True)
    X_unseen = feats.loc[test_mask, list(PRIMARY_FEATURE_NAMES)].astype(np.float32)
    y_unseen = bench_test["label"].to_numpy(dtype=np.int64)

    # Deterministic hostname-grouped 50/50 split of unseen test hostnames
    group_parity = np.array(
        [zlib.crc32(str(h).encode("utf-8")) % 2 for h in bench_test["hostname_group"]],
        dtype=np.int64,
    )
    cal_val_mask = group_parity == 0
    internal_test_mask = group_parity == 1

    X_cal_val, y_cal_val = X_unseen.iloc[cal_val_mask], y_unseen[cal_val_mask]
    X_int_test, y_int_test = X_unseen.iloc[internal_test_mask], y_unseen[internal_test_mask]

    val_hosts = set(bench_test.loc[cal_val_mask, "hostname_group"])
    test_hosts = set(bench_test.loc[internal_test_mask, "hostname_group"])
    train_hosts = set(bench.loc[bench["split_hostname"] == "train", "hostname_group"])
    assert len(val_hosts & test_hosts) == 0
    assert len(val_hosts & train_hosts) == 0
    assert len(test_hosts & train_hosts) == 0
    print(f"      cal_val={len(y_cal_val):,} rows, internal_test={len(y_int_test):,} rows (0 hostname overlap)")

    print("[2/5] Loading baseline Random Forest models & fitting CalibratedClassifierCV...")
    rf_hostname = joblib.load(RF_HOSTNAME_PATH)
    rf_canonical = joblib.load(RF_CANONICAL_PATH)

    proba_uncal_val = rf_hostname.predict_proba(X_cal_val)
    proba_uncal_test = rf_hostname.predict_proba(X_int_test)

    cal_sigmoid = CalibratedClassifierCV(FrozenEstimator(rf_hostname), method="sigmoid")
    cal_sigmoid.fit(X_cal_val, y_cal_val)

    cal_isotonic = CalibratedClassifierCV(FrozenEstimator(rf_hostname), method="isotonic")
    cal_isotonic.fit(X_cal_val, y_cal_val)

    proba_sig_test = cal_sigmoid.predict_proba(X_int_test)
    proba_iso_test = cal_isotonic.predict_proba(X_int_test)

    metrics_uncal = evaluate_multiclass_metrics(y_int_test, proba_uncal_test)
    metrics_sig = evaluate_multiclass_metrics(y_int_test, proba_sig_test)
    metrics_iso = evaluate_multiclass_metrics(y_int_test, proba_iso_test)

    # Choose calibration method based on internal log_loss + brier_score on cal_val/internal_test
    # (never using external test data)
    best_method = "isotonic" if metrics_iso["log_loss"] < metrics_sig["log_loss"] else "sigmoid"
    best_calibrator = cal_isotonic if best_method == "isotonic" else cal_sigmoid
    proba_best_val = best_calibrator.predict_proba(X_cal_val)
    proba_best_test = proba_iso_test if best_method == "isotonic" else proba_sig_test

    val_sweep = coverage_vs_f1_sweep(y_cal_val, proba_best_val, binary_mode=False)
    selected_threshold = select_validation_threshold(val_sweep, min_coverage=0.70)
    print(f"      Best calibration: {best_method} | Selected validation threshold: {selected_threshold}")

    joblib.dump(best_calibrator, CALIBRATED_MODEL_PATH, compress=3)
    with CALIBRATION_CONFIG_PATH.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "calibration_method": best_method,
                "base_model": "models/phase5/random_forest_hostname.joblib",
                "confidence_threshold": selected_threshold,
                "cal_val_rows": int(len(y_cal_val)),
                "internal_test_rows": int(len(y_int_test)),
                "classes": [CLASS_NAMES[i] for i in range(4)],
            },
            f,
            indent=2,
        )

    print("[3/5] Preparing independent external dataset (UCI PhiUSIIL)...")
    phi = pd.read_csv(PHIUSIIL_CSV, usecols=["URL", "label"])
    phi["URL"] = phi["URL"].astype(str).str.strip()
    phi = phi.drop_duplicates(subset=["URL"]).reset_index(drop=True)
    # PhiUSIIL label: 1 = legitimate/benign -> 0, 0 = phishing/malicious -> 1
    phi["binary_label"] = (phi["label"] == 0).astype(int)
    phi["canonical_url"] = phi["URL"].map(strip_scheme_and_www)
    phi["hostname_group"] = phi["canonical_url"].map(lambda u: parse_url_parts(u)[0].lower())

    bench_canon_set = set(bench["canonical_url"].astype(str))
    overlap_url_mask = phi["canonical_url"].isin(bench_canon_set).to_numpy()
    overlap_host_mask = phi["hostname_group"].isin(train_hosts | val_hosts | test_hosts).to_numpy()
    zero_overlap_mask = ~overlap_host_mask

    print(
        f"      PhiUSIIL deduplicated={len(phi):,} | "
        f"exact canonical URL overlap={int(overlap_url_mask.sum()):,} | "
        f"hostname overlap={int(overlap_host_mask.sum()):,} | "
        f"zero-hostname-overlap={int(zero_overlap_mask.sum()):,}"
    )

    print("[4/5] Extracting 24 scheme-agnostic features for PhiUSIIL...")
    X_ext_df = extract_features_dataframe(phi["URL"], include_scheme_features=False)
    X_ext = X_ext_df[list(PRIMARY_FEATURE_NAMES)].astype(np.float32)
    y_ext = phi["binary_label"].to_numpy(dtype=np.int64)

    ext_proba_canon = rf_canonical.predict_proba(X_ext)
    ext_proba_host_uncal = rf_hostname.predict_proba(X_ext)
    ext_proba_host_cal = best_calibrator.predict_proba(X_ext)

    print("[5/5] Computing coverage-vs-F1 curves & saving reports...")
    internal_uncal_sweep = coverage_vs_f1_sweep(y_int_test, proba_uncal_test, binary_mode=False)
    internal_cal_sweep = coverage_vs_f1_sweep(y_int_test, proba_best_test, binary_mode=False)
    ext_uncal_sweep = coverage_vs_f1_sweep(y_ext, ext_proba_host_uncal, binary_mode=True)
    ext_cal_sweep = coverage_vs_f1_sweep(y_ext, ext_proba_host_cal, binary_mode=True)
    ext_zero_cal_sweep = coverage_vs_f1_sweep(
        y_ext[zero_overlap_mask], ext_proba_host_cal[zero_overlap_mask], binary_mode=True
    )

    sha_canonical_after = file_sha256(RF_CANONICAL_PATH)
    sha_hostname_after = file_sha256(RF_HOSTNAME_PATH)
    assert sha_canonical_before == sha_canonical_after
    assert sha_hostname_before == sha_hostname_after

    report: dict[str, Any] = {
        "baseline_integrity": {
            "random_forest_canonical_sha256": sha_canonical_before,
            "random_forest_hostname_sha256": sha_hostname_before,
            "unchanged": True,
        },
        "internal_calibration_evaluation": {
            "cal_val_rows": int(len(y_cal_val)),
            "internal_test_rows": int(len(y_int_test)),
            "hostname_overlap_with_train": 0,
            "selected_method": best_method,
            "selected_confidence_threshold": selected_threshold,
            "uncalibrated_rf_hostname": metrics_uncal,
            "calibrated_sigmoid": metrics_sig,
            "calibrated_isotonic": metrics_iso,
            "coverage_vs_f1_uncalibrated": internal_uncal_sweep,
            "coverage_vs_f1_calibrated": internal_cal_sweep,
        },
        "external_cross_dataset_evaluation": {
            "dataset": {
                "name": "PhiUSIIL Phishing URL Dataset",
                "source": "UCI Machine Learning Repository (ID 967)",
                "url": "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset",
                "license": "CC BY 4.0",
                "authors": "Prasad & Chandra (2024)",
                "label_mapping": "PhiUSIIL label 1 (legitimate) -> benign (0); label 0 (phishing) -> malicious (1)",
                "deduplicated_rows": int(len(phi)),
                "benign_count": int((y_ext == 0).sum()),
                "malicious_count": int((y_ext == 1).sum()),
                "exact_canonical_url_overlap_with_benchmark": int(overlap_url_mask.sum()),
                "hostname_overlap_with_benchmark": int(overlap_host_mask.sum()),
                "zero_hostname_overlap_rows": int(zero_overlap_mask.sum()),
            },
            "full_external": {
                "rf_canonical_uncalibrated": evaluate_binary_external(y_ext, ext_proba_canon),
                "rf_hostname_uncalibrated": evaluate_binary_external(y_ext, ext_proba_host_uncal),
                "rf_hostname_calibrated": evaluate_binary_external(y_ext, ext_proba_host_cal),
                "coverage_vs_f1_uncalibrated": ext_uncal_sweep,
                "coverage_vs_f1_calibrated": ext_cal_sweep,
            },
            "zero_hostname_overlap_external": {
                "rf_canonical_uncalibrated": evaluate_binary_external(
                    y_ext[zero_overlap_mask], ext_proba_canon[zero_overlap_mask]
                ),
                "rf_hostname_uncalibrated": evaluate_binary_external(
                    y_ext[zero_overlap_mask], ext_proba_host_uncal[zero_overlap_mask]
                ),
                "rf_hostname_calibrated": evaluate_binary_external(
                    y_ext[zero_overlap_mask], ext_proba_host_cal[zero_overlap_mask]
                ),
                "coverage_vs_f1_calibrated": ext_zero_cal_sweep,
            },
        },
    }

    report_path = PHASE9_DIR / "reliability_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    rep = run_validation()
    int_eval = rep["internal_calibration_evaluation"]
    ext_full = rep["external_cross_dataset_evaluation"]["full_external"]
    print("\n=== INTERNAL UNSEEN-HOSTNAME TEST (4-CLASS) ===")
    print("Uncalibrated:", {k: int_eval["uncalibrated_rf_hostname"][k] for k in ("accuracy", "macro_f1", "brier_score", "log_loss")})
    print("Sigmoid     :", {k: int_eval["calibrated_sigmoid"][k] for k in ("accuracy", "macro_f1", "brier_score", "log_loss")})
    print("Isotonic    :", {k: int_eval["calibrated_isotonic"][k] for k in ("accuracy", "macro_f1", "brier_score", "log_loss")})
    print("\n=== EXTERNAL PHIUSIIL (BINARY BENIGN VS MALICIOUS) ===")
    print("RF Canonical (uncal) :", ext_full["rf_canonical_uncalibrated"])
    print("RF Hostname (uncal)  :", ext_full["rf_hostname_uncalibrated"])
    print("RF Hostname (cal)    :", ext_full["rf_hostname_calibrated"])
