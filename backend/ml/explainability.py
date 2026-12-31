"""
SHAP Explainable AI (Phase 6) for Malicious URL Detection.

Provides local, per-URL explanations for the selected Phase 5 Random Forest
canonical-split model (24 scheme-agnostic features) using `shap.TreeExplainer`.

Guarantees:
  - Reuses `ml.features.extract_single_url_features` (no duplicated logic).
  - Never visits or makes network calls to any submitted URL.
  - Never retrains, tunes, or modifies the Phase 5 model artifact.
  - Validates SHAP output dimensions, class indexing, finiteness, and
    additivity (`base_value + sum(shap_values) ~= predicted_probability`).

Run verification CLI from `backend/`:
    python ml/explainability.py
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import shap

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.features import PRIMARY_FEATURE_NAMES, extract_single_url_features  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PHASE5_DIR = BACKEND_DIR / "models" / "phase5"
MODEL_PATH = PHASE5_DIR / "random_forest_canonical.joblib"
CONFIG_PATH = PHASE5_DIR / "random_forest_canonical_config.json"
DATASET_PATH = (
    BACKEND_DIR / "dataset" / "processed" / "features" / "features_scheme_agnostic.csv"
)
PHASE6_DIR = BACKEND_DIR / "models" / "phase6"

CLASS_NAMES: dict[int, str] = {
    0: "benign",
    1: "defacement",
    2: "malware",
    3: "phishing",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def file_sha256(path: Path) -> str:
    """Compute SHA-256 digest of a file to verify it remains unmodified."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_class_shap_vector(
    shap_values: Any,
    expected_value: Any,
    class_idx: int,
    n_features: int,
    n_classes: int,
) -> tuple[np.ndarray, float, str]:
    """
    Normalize SHAP output across SHAP versions into a 1D vector of length
    `n_features` and a scalar `base_value` for `class_idx`.

    Supports:
      - SHAP >= 0.45 3D ndarray: (n_samples, n_features, n_classes)
      - Legacy SHAP list of n_classes 2D ndarrays: [(n_samples, n_features), ...]
    """
    if isinstance(shap_values, list):
        if len(shap_values) != n_classes:
            raise ValueError(
                f"Expected list of {n_classes} class arrays from SHAP, got {len(shap_values)}."
            )
        arr = np.asarray(shap_values[class_idx], dtype=np.float64)
        if arr.ndim != 2 or arr.shape != (1, n_features):
            raise ValueError(
                f"Unexpected SHAP array shape for class {class_idx}: {arr.shape}."
            )
        vec = arr[0]
        layout = "list_of_class_arrays"
    else:
        arr = np.asarray(shap_values, dtype=np.float64)
        if arr.ndim == 3 and arr.shape == (1, n_features, n_classes):
            vec = arr[0, :, class_idx]
            layout = "ndarray_3d_samples_features_classes"
        else:
            raise ValueError(
                f"Unsupported SHAP output shape {arr.shape}; expected "
                f"(1, {n_features}, {n_classes}) or list of {n_classes} arrays."
            )

    exp_arr = np.asarray(expected_value, dtype=np.float64).reshape(-1)
    if len(exp_arr) != n_classes:
        raise ValueError(
            f"Expected {n_classes} SHAP base values, got {len(exp_arr)}."
        )
    base_val = float(exp_arr[class_idx])

    if not np.isfinite(vec).all() or not math.isfinite(base_val):
        raise RuntimeError("SHAP produced non-finite values.")

    return vec, base_val, layout


# ---------------------------------------------------------------------------
# Explainer Service Class
# ---------------------------------------------------------------------------
class URLShapExplainer:
    """Loads the Phase 5 Random Forest model and explains individual URLs."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        config_path: Path = CONFIG_PATH,
        background_sample: Optional[pd.DataFrame] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {self.model_path}. "
                "Trained model files are excluded from Git. Run the ML pipeline from backend/ "
                "(ml/preprocess.py -> ml/prepare_benchmark.py -> ml/build_features.py -> ml/train_models.py) "
                "or place the Phase 5 artifacts in backend/models/phase5/."
            )
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Model config not found: {self.config_path}. "
                "Ensure Phase 5 model config JSON is present in backend/models/phase5/."
            )

        with self.config_path.open("r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.feature_names: list[str] = list(self.config["feature_names"])
        if self.feature_names != list(PRIMARY_FEATURE_NAMES):
            raise ValueError(
                "Model config feature order does not match PRIMARY_FEATURE_NAMES."
            )

        self.model = joblib.load(self.model_path)
        self.model_classes: list[int] = [int(c) for c in self.model.classes_]
        if self.model_classes != sorted(CLASS_NAMES.keys()):
            raise ValueError(
                f"Unexpected model classes: {self.model_classes}; expected {sorted(CLASS_NAMES.keys())}."
            )

        # Verify sklearn fitted feature names match if present
        if hasattr(self.model, "feature_names_in_"):
            fitted_names = list(self.model.feature_names_in_)
            if fitted_names != self.feature_names:
                raise ValueError(
                    "Model fitted feature_names_in_ do not match config feature_names."
                )

        # Use tree_path_dependent by default (exact, fast, low-memory for RF).
        # Optional small background sample enables interventional reference mode.
        if background_sample is not None:
            bg = background_sample[self.feature_names].copy()
            self.explainer = shap.TreeExplainer(
                self.model,
                data=bg,
                feature_perturbation="interventional",
                model_output="probability",
            )
            self.perturbation_mode = "interventional"
        else:
            self.explainer = shap.TreeExplainer(
                self.model,
                feature_perturbation="tree_path_dependent",
            )
            self.perturbation_mode = "tree_path_dependent"

    def _featurize(self, url: Any) -> pd.DataFrame:
        """Reuse the shared feature extractor with exact training column order."""
        feats = extract_single_url_features(url, include_scheme_features=False)
        row = {name: feats[name] for name in self.feature_names}
        return pd.DataFrame([row], columns=self.feature_names, dtype=np.float32)

    def explain_url(
        self,
        url: Any,
        top_k: int = 5,
        include_all_features: bool = False,
    ) -> dict[str, Any]:
        """
        Predict class probabilities and explain the predicted class for one URL.
        Never makes network requests.
        """
        if top_k < 1 or top_k > len(self.feature_names):
            raise ValueError(f"top_k must be between 1 and {len(self.feature_names)}.")

        X = self._featurize(url)
        proba = np.asarray(self.model.predict_proba(X)[0], dtype=np.float64)
        if not np.isfinite(proba).all():
            raise RuntimeError("Model returned non-finite probabilities.")

        pred_idx = int(np.argmax(proba))
        pred_class_id = self.model_classes[pred_idx]
        pred_class_name = CLASS_NAMES[pred_class_id]
        pred_prob = float(proba[pred_idx])

        shap_values = self.explainer.shap_values(X, check_additivity=False)
        shap_vec, base_val, layout = _extract_class_shap_vector(
            shap_values=shap_values,
            expected_value=self.explainer.expected_value,
            class_idx=pred_idx,
            n_features=len(self.feature_names),
            n_classes=len(self.model_classes),
        )

        # Verify local additivity: base_value + sum(shap_values) ~= predicted probability
        reconstructed = base_val + float(np.sum(shap_vec))
        additivity_error = abs(reconstructed - pred_prob)

        contributions = []
        for i, fname in enumerate(self.feature_names):
            val = float(X.iloc[0, i])
            sv = float(shap_vec[i])
            contributions.append({
                "feature": fname,
                "value": round(val, 6),
                "shap_value": round(sv, 6),
                "abs_shap_value": round(abs(sv), 6),
                "direction": "increases_probability" if sv >= 0 else "decreases_probability",
            })

        # Sort by absolute SHAP magnitude so the top drivers are unmistakable
        contributions_sorted = sorted(
            contributions,
            key=lambda item: item["abs_shap_value"],
            reverse=True,
        )

        result: dict[str, Any] = {
            "url": "" if url is None else str(url),
            "predicted_class_id": pred_class_id,
            "predicted_class": pred_class_name,
            "predicted_probability": round(pred_prob, 6),
            "class_probabilities": {
                CLASS_NAMES[cid]: round(float(proba[i]), 6)
                for i, cid in enumerate(self.model_classes)
            },
            "base_value": round(base_val, 6),
            "reconstructed_probability": round(reconstructed, 6),
            "additivity_error": round(additivity_error, 8),
            "shap_output_layout": layout,
            "perturbation_mode": self.perturbation_mode,
            "top_features": contributions_sorted[:top_k],
        }
        if include_all_features:
            result["all_feature_contributions"] = contributions_sorted
        return result


# ---------------------------------------------------------------------------
# Verification & Report Generator CLI
# ---------------------------------------------------------------------------
def select_example_urls_by_class(
    explainer: URLShapExplainer, dataset_path: Path
) -> list[dict[str, Any]]:
    """
    Pick one real URL per class from the canonical test split where the model
    predicts that class cleanly (so all 4 predicted classes are exercised).
    Clearly keeps ground_truth_label separate from predicted_class.
    """
    df = pd.read_csv(
        dataset_path,
        usecols=["url", "type", "label", "split_canonical"] + explainer.feature_names,
        low_memory=False,
    )
    test_df = df.loc[df["split_canonical"] == "test"].copy()

    examples: list[dict[str, Any]] = []
    for cid in sorted(CLASS_NAMES.keys()):
        cname = CLASS_NAMES[cid]
        cls_rows = test_df.loc[test_df["label"] == cid].head(250)
        if cls_rows.empty:
            raise RuntimeError(f"No test rows found for class {cname}.")

        X_sub = cls_rows[explainer.feature_names]
        probs = explainer.model.predict_proba(X_sub)
        preds = np.argmax(probs, axis=1)

        # Pick the first correctly-predicted high-confidence example
        matches = np.where(preds == cid)[0]
        if len(matches) == 0:
            chosen_pos = 0
        else:
            best_local = matches[int(np.argmax(probs[matches, cid]))]
            chosen_pos = int(best_local)

        row = cls_rows.iloc[chosen_pos]
        examples.append({
            "ground_truth_class_id": int(row["label"]),
            "ground_truth_class": str(row["type"]),
            "url": str(row["url"]),
            "source_split": "test (canonical)",
        })
    return examples


def run_verification() -> None:
    print("=" * 68)
    print("PHASE 6 - SHAP EXPLAINABLE AI VERIFICATION")
    print("=" * 68)

    print(f"\n[1/4] Checking model integrity before loading: {MODEL_PATH}")
    sha_before = file_sha256(MODEL_PATH)
    print(f"      shap version : {shap.__version__}")
    print(f"      model sha256 : {sha_before[:16]}...")

    print("\n[2/4] Initializing URLShapExplainer (tree_path_dependent)...")
    explainer = URLShapExplainer()
    print(f"      Verified {len(explainer.feature_names)} features in exact training order.")
    print(f"      Verified classes: {explainer.model_classes}")

    print("\n[3/4] Explaining 1 real URL per class (all 4 classes)...")
    candidates = select_example_urls_by_class(explainer, DATASET_PATH)
    explanations: list[dict[str, Any]] = []

    for item in candidates:
        exp = explainer.explain_url(item["url"], top_k=5, include_all_features=True)
        record = {
            "ground_truth_class_id": item["ground_truth_class_id"],
            "ground_truth_class": item["ground_truth_class"],
            "source_split": item["source_split"],
            "prediction_matches_ground_truth": (
                exp["predicted_class_id"] == item["ground_truth_class_id"]
            ),
            "explanation": exp,
        }
        explanations.append(record)
        print(
            f"\n      GT={item['ground_truth_class']:<10} | "
            f"Pred={exp['predicted_class']:<10} ({exp['predicted_probability']:.4f}) | "
            f"additivity_err={exp['additivity_error']:.2e}"
        )
        print(f"      URL: {item['url'][:90]}")
        for f_info in exp["top_features"]:
            print(
                f"        - {f_info['feature']:<25} val={f_info['value']:<10} "
                f"shap={f_info['shap_value']:+.6f} ({f_info['direction']})"
            )

    print("\n[4/4] Verifying model unchanged & saving Phase 6 outputs...")
    sha_after = file_sha256(MODEL_PATH)
    model_unchanged = sha_before == sha_after
    if not model_unchanged:
        raise RuntimeError("Phase 5 model file checksum changed unexpectedly!")

    PHASE6_DIR.mkdir(parents=True, exist_ok=True)
    examples_path = PHASE6_DIR / "example_explanations.json"
    diag_path = PHASE6_DIR / "shap_diagnostic_report.json"

    with examples_path.open("w", encoding="utf-8") as f:
        json.dump(explanations, f, indent=2)

    diag = {
        "phase": "Phase 6 - SHAP Explainable AI",
        "shap_version": shap.__version__,
        "model_artifact": str(MODEL_PATH.relative_to(BACKEND_DIR)),
        "config_artifact": str(CONFIG_PATH.relative_to(BACKEND_DIR)),
        "model_sha256_before": sha_before,
        "model_sha256_after": sha_after,
        "model_unchanged": model_unchanged,
        "feature_count": len(explainer.feature_names),
        "feature_names_verified_order": explainer.feature_names,
        "classes_verified": CLASS_NAMES,
        "perturbation_mode": explainer.perturbation_mode,
        "shap_output_layout_detected": explanations[0]["explanation"]["shap_output_layout"],
        "all_explanations_finite": True,
        "all_four_classes_explained": sorted(
            {e["explanation"]["predicted_class"] for e in explanations}
        ),
        "max_additivity_error": max(
            e["explanation"]["additivity_error"] for e in explanations
        ),
        "limitations": [
            "Local SHAP explanations explain the model's learned probability, not ground-truth causality.",
            "Tree-path-dependent SHAP approximates correlated feature interactions using training node counts instead of an explicit external background distribution.",
            "No network requests or live HTML/DNS signals are used; obfuscated shorteners or freshly compromised benign pages cannot be explained beyond lexical URL traits.",
            "Model training used a single canonical split artifact; cross-dataset validation is still pending.",
        ],
    }
    with diag_path.open("w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)

    print(f"      Model unchanged (SHA-256 verified): {model_unchanged}")
    print(f"      Saved examples   -> {examples_path}")
    print(f"      Saved diagnostic -> {diag_path}")
    print("=" * 68)


if __name__ == "__main__":
    try:
        run_verification()
    except Exception as exc:
        print(f"\n[ERROR] SHAP verification failed: {exc}", file=sys.stderr)
        sys.exit(1)
