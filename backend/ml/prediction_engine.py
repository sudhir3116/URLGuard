"""
Phase 7: Reusable URL Prediction and Intelligent Risk-Scoring Engine.

Combines the verified Phase 5 Random Forest canonical model (24 scheme-agnostic
features) with the Phase 6 SHAP TreeExplainer into a single-load inference
engine suitable for FastAPI integration.

Guarantees:
  - Loads the Random Forest model and SHAP explainer ONCE per engine instance.
  - Reuses `ml.explainability.URLShapExplainer` and `ml.features` directly
    (zero duplicated feature extraction or SHAP logic).
  - Never visits submitted URLs or performs HTTP/DNS lookups.
  - Never modifies Phase 5 model artifacts.

Run verification CLI from `backend/`:
    python ml/prediction_engine.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Optional

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import joblib  # noqa: E402

from ml.explainability import (  # noqa: E402
    CLASS_NAMES,
    CONFIG_PATH,
    MODEL_PATH,
    PHASE6_DIR,
    URLShapExplainer,
    file_sha256,
)
from ml.url_xray import build_url_xray  # noqa: E402

# ---------------------------------------------------------------------------
# Configurable Risk-Scoring & Uncertainty Policy (Single Source of Truth)
# ---------------------------------------------------------------------------
RISK_METHOD = "100 * (1 - P(benign))"
RISK_DISCLAIMER = (
    "Model-derived lexical risk indicator based on 100 * (1 - P(benign)). "
    "Calibrated probabilities reflect in-distribution confidence on the model's "
    "training/validation domain, not a real-world probability of attack or actual harm. "
    "Neither a benign prediction nor an Uncertain verdict guarantees a URL is safe."
)
UNCERTAIN_LABEL = "Uncertain"
UNCERTAINTY_NOTE = (
    "Uncertain means the model's confidence is below the configured threshold "
    "and it cannot reliably classify this URL from lexical text alone; it does "
    "not mean the URL is safe."
)
DEFAULT_CONFIDENCE_THRESHOLD = 0.75
MAX_URL_LENGTH = 4096

# Ordered upper-bound thresholds (exclusive upper bound except final 100.0):
#   0.00 - 19.99 -> Low
#  20.00 - 49.99 -> Moderate
#  50.00 - 79.99 -> High
#  80.00 - 100.0 -> Critical
RISK_LEVEL_THRESHOLDS: tuple[tuple[float, str], ...] = (
    (20.0, "Low"),
    (50.0, "Moderate"),
    (80.0, "High"),
    (100.0, "Critical"),
)

PHASE7_DIR = BACKEND_DIR / "models" / "phase7"
PHASE6_EXAMPLES_PATH = PHASE6_DIR / "example_explanations.json"
PHASE9_DIR = BACKEND_DIR / "models" / "phase9"
CALIBRATED_MODEL_PATH = PHASE9_DIR / "calibrated_rf_hostname.joblib"
CALIBRATION_CONFIG_PATH = PHASE9_DIR / "calibration_config.json"


# ---------------------------------------------------------------------------
# Validation & Risk-Scoring Functions
# ---------------------------------------------------------------------------
def validate_url_input(raw_url: Any) -> str:
    """
    Validate and lightly sanitize a user-submitted URL string without
    altering lexical content or making any network requests.
    """
    if raw_url is None:
        raise ValueError("URL input cannot be None.")
    if not isinstance(raw_url, str):
        raise ValueError(f"URL input must be a string, got {type(raw_url).__name__}.")

    cleaned = re.sub(r"[\r\n\t]", "", raw_url).strip()
    if not cleaned:
        raise ValueError("URL input cannot be empty or whitespace-only.")
    if len(cleaned) > MAX_URL_LENGTH:
        raise ValueError(
            f"URL length ({len(cleaned)}) exceeds maximum allowed ({MAX_URL_LENGTH})."
        )
    return cleaned


def classify_risk_level(
    score: float,
    thresholds: tuple[tuple[float, str], ...] = RISK_LEVEL_THRESHOLDS,
) -> str:
    """Map a clamped [0, 100] risk score to its configured risk level."""
    clamped = max(0.0, min(100.0, float(score)))
    for upper_bound, level_name in thresholds[:-1]:
        if clamped < upper_bound:
            return level_name
    return thresholds[-1][1]


def compute_risk_assessment(
    benign_probability: float,
    thresholds: tuple[tuple[float, str], ...] = RISK_LEVEL_THRESHOLDS,
) -> dict[str, Any]:
    """
    Compute the model-derived risk index (0-100) and risk level from P(benign).
    """
    if not math.isfinite(benign_probability):
        raise RuntimeError(f"Non-finite benign probability: {benign_probability}")

    raw_score = 100.0 * (1.0 - float(benign_probability))
    clamped_score = max(0.0, min(100.0, raw_score))
    rounded_score = round(clamped_score, 2)
    return {
        "score": rounded_score,
        "level": classify_risk_level(rounded_score, thresholds=thresholds),
        "method": RISK_METHOD,
        "note": RISK_DISCLAIMER,
    }


# ---------------------------------------------------------------------------
# Reusable Prediction Engine
# ---------------------------------------------------------------------------
class URLPredictionEngine:
    """
    Single-load URL classification, risk-scoring, and SHAP explanation engine.
    Designed to be instantiated once at FastAPI startup and reused per request.
    """

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        config_path: Path = CONFIG_PATH,
        thresholds: tuple[tuple[float, str], ...] = RISK_LEVEL_THRESHOLDS,
        confidence_threshold: Optional[float] = None,
        use_calibration: bool = True,
    ) -> None:
        # Delegate model loading, config validation, and SHAP setup to Phase 6
        self.explainer = URLShapExplainer(
            model_path=model_path,
            config_path=config_path,
        )
        self.model = self.explainer.model
        self.feature_names = self.explainer.feature_names
        self.model_classes = self.explainer.model_classes
        self.thresholds = thresholds

        self.calibrator: Any = None
        self.calibration_method: Optional[str] = None
        loaded_threshold = DEFAULT_CONFIDENCE_THRESHOLD

        if CALIBRATION_CONFIG_PATH.exists():
            try:
                with CALIBRATION_CONFIG_PATH.open("r", encoding="utf-8") as f:
                    cal_cfg = json.load(f)
                loaded_threshold = float(
                    cal_cfg.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)
                )
                self.calibration_method = cal_cfg.get("calibration_method")
            except Exception:
                loaded_threshold = DEFAULT_CONFIDENCE_THRESHOLD

        if use_calibration and CALIBRATED_MODEL_PATH.exists():
            self.calibrator = joblib.load(CALIBRATED_MODEL_PATH)

        self.confidence_threshold: float = (
            float(confidence_threshold)
            if confidence_threshold is not None
            else loaded_threshold
        )

    def predict(
        self,
        raw_url: Any,
        top_k: int = 5,
        include_explanation: bool = True,
        confidence_threshold: Optional[float] = None,
        use_calibration: Optional[bool] = None,
    ) -> dict[str, Any]:
        """
        Validate URL, predict class & probabilities (calibrated when enabled),
        apply abstention threshold for Uncertain verdict, calculate risk indicator,
        and attach top-k SHAP explanations.
        """
        clean_url = validate_url_input(raw_url)
        threshold = (
            float(confidence_threshold)
            if confidence_threshold is not None
            else self.confidence_threshold
        )
        apply_cal = (
            (self.calibrator is not None)
            if use_calibration is None
            else (bool(use_calibration) and self.calibrator is not None)
        )

        all_contribs: list[dict[str, Any]] | None = None
        shap_explained_class = "benign"
        if include_explanation:
            exp = self.explainer.explain_url(
                clean_url, top_k=top_k, include_all_features=True
            )
            probabilities = exp["class_probabilities"]
            pred_class_id = exp["predicted_class_id"]
            pred_class_name = exp["predicted_class"]
            shap_explained_class = pred_class_name
            confidence = exp["predicted_probability"]
            all_contribs = exp.get("all_feature_contributions")
            explanation_block: dict[str, Any] = {
                "method": "SHAP",
                "perturbation_mode": exp["perturbation_mode"],
                "base_value": exp["base_value"],
                "additivity_error": exp["additivity_error"],
                "top_features": exp["top_features"],
            }
        else:
            X = self.explainer._featurize(clean_url)
            proba = self.model.predict_proba(X)[0]
            if not all(math.isfinite(float(p)) for p in proba):
                raise RuntimeError("Model returned non-finite probabilities.")
            pred_idx = max(range(len(proba)), key=lambda i: float(proba[i]))
            pred_class_id = self.model_classes[pred_idx]
            pred_class_name = CLASS_NAMES[pred_class_id]
            shap_explained_class = pred_class_name
            confidence = round(float(proba[pred_idx]), 6)
            probabilities = {
                CLASS_NAMES[cid]: round(float(proba[i]), 6)
                for i, cid in enumerate(self.model_classes)
            }
            explanation_block = {"method": "SHAP", "top_features": []}

        if apply_cal:
            X_cal = self.explainer._featurize(clean_url)
            cal_proba = self.calibrator.predict_proba(X_cal)[0]
            if not all(math.isfinite(float(p)) for p in cal_proba):
                raise RuntimeError("Calibrator returned non-finite probabilities.")
            pred_idx = max(range(len(cal_proba)), key=lambda i: float(cal_proba[i]))
            pred_class_id = self.model_classes[pred_idx]
            pred_class_name = CLASS_NAMES[pred_class_id]
            confidence = round(float(cal_proba[pred_idx]), 6)
            probabilities = {
                CLASS_NAMES[cid]: round(float(cal_proba[i]), 6)
                for i, cid in enumerate(self.model_classes)
            }

        abstained = confidence < threshold
        verdict = UNCERTAIN_LABEL if abstained else pred_class_name

        risk = compute_risk_assessment(
            benign_probability=probabilities["benign"],
            thresholds=self.thresholds,
        )
        xray = build_url_xray(
            url=clean_url,
            predicted_class=shap_explained_class,
            all_feature_contributions=all_contribs,
        )

        return {
            "url": clean_url,
            "verdict": verdict,
            "abstained": abstained,
            "confidence_threshold": threshold,
            "calibrated": apply_cal,
            "uncertainty_note": UNCERTAINTY_NOTE if abstained else None,
            "prediction": {
                "class_id": pred_class_id,
                "class_name": pred_class_name,
                "confidence": confidence,
            },
            "probabilities": probabilities,
            "risk": risk,
            "explanation": explanation_block,
            "url_components": xray["url_components"],
            "global_features": xray["global_features"],
        }


# Lazy singleton for convenient FastAPI dependency injection
_DEFAULT_ENGINE: Optional[URLPredictionEngine] = None


def get_prediction_engine() -> URLPredictionEngine:
    """Return a shared singleton URLPredictionEngine instance."""
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = URLPredictionEngine()
    return _DEFAULT_ENGINE


# ---------------------------------------------------------------------------
# Phase 7 Verification & Artifact Generation CLI
# ---------------------------------------------------------------------------
def run_verification() -> None:
    print("=" * 68)
    print("PHASE 7 - INTELLIGENT URL RISK SCORING VERIFICATION")
    print("=" * 68)

    sha_before = file_sha256(MODEL_PATH)
    print(f"\n[1/4] Model SHA-256 before : {sha_before[:16]}...")

    print("\n[2/4] Initializing URLPredictionEngine (single load)...")
    engine = get_prediction_engine()
    print(f"      Verified {len(engine.feature_names)} features & classes {engine.model_classes}.")

    print("\n[3/4] Running predictions on 4 representative test-split URLs...")
    if not PHASE6_EXAMPLES_PATH.exists():
        raise FileNotFoundError(
            f"Phase 6 examples not found: {PHASE6_EXAMPLES_PATH}. "
            "Run ml/explainability.py first."
        )
    with PHASE6_EXAMPLES_PATH.open("r", encoding="utf-8") as f:
        phase6_items = json.load(f)

    example_outputs: list[dict[str, Any]] = []
    for item in phase6_items:
        url = item["explanation"]["url"]
        gt_label = item["ground_truth_class"]
        gt_id = item["ground_truth_class_id"]
        result = engine.predict(url, top_k=5, include_explanation=True)

        example_outputs.append({
            "ground_truth": {
                "class_id": gt_id,
                "class_name": gt_label,
                "source_split": item["source_split"],
            },
            "prediction_matches_ground_truth": (
                result["prediction"]["class_id"] == gt_id
            ),
            "engine_response": result,
        })
        print(
            f"      GT={gt_label:<10} | Pred={result['prediction']['class_name']:<10} "
            f"({result['prediction']['confidence']:.4f}) | "
            f"Risk={result['risk']['score']:>6.2f} ({result['risk']['level']})"
        )

    sha_after = file_sha256(MODEL_PATH)
    model_unchanged = sha_before == sha_after
    if not model_unchanged:
        raise RuntimeError("Phase 5 model artifact checksum changed!")

    print("\n[4/4] Saving Phase 7 reports...")
    PHASE7_DIR.mkdir(parents=True, exist_ok=True)
    examples_path = PHASE7_DIR / "phase7_example_predictions.json"
    diag_path = PHASE7_DIR / "phase7_diagnostic_report.json"
    summary_path = PHASE7_DIR / "phase7_summary.md"

    with examples_path.open("w", encoding="utf-8") as f:
        json.dump(example_outputs, f, indent=2)

    diag = {
        "phase": "Phase 7 - Intelligent URL Risk Scoring",
        "model_artifact": str(MODEL_PATH.relative_to(BACKEND_DIR)),
        "model_sha256_before": sha_before,
        "model_sha256_after": sha_after,
        "model_unchanged": model_unchanged,
        "feature_count": len(engine.feature_names),
        "feature_order_verified": engine.feature_names,
        "classes_verified": CLASS_NAMES,
        "risk_method": RISK_METHOD,
        "risk_thresholds": [
            {"range": "0.00 - 19.99", "level": "Low"},
            {"range": "20.00 - 49.99", "level": "Moderate"},
            {"range": "50.00 - 79.99", "level": "High"},
            {"range": "80.00 - 100.00", "level": "Critical"},
        ],
        "disclaimer": RISK_DISCLAIMER,
        "example_count": len(example_outputs),
        "all_predictions_valid": all(
            0.0 <= e["engine_response"]["risk"]["score"] <= 100.0
            and abs(sum(e["engine_response"]["probabilities"].values()) - 1.0) < 1e-3
            for e in example_outputs
        ),
        "limitations": [
            RISK_DISCLAIMER,
            "Uses lexical scheme-agnostic features only; no live DNS/HTTP/HTML inspection.",
            "Thresholds are initial heuristic bands and are not empirically calibrated against deployment false-positive costs.",
            "FastAPI endpoint and MongoDB logging are planned for the next integration phase.",
        ],
    }
    with diag_path.open("w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)

    md_lines = [
        "# Phase 7 Summary: Intelligent URL Risk Scoring",
        "",
        "## Risk-Scoring Formula & Thresholds",
        f"- Formula: `{RISK_METHOD}` (clamped to `[0, 100]`)",
        "- Configured bands (single source of truth in `backend/ml/prediction_engine.py`):",
        "  - `0.00 – 19.99`: **Low**",
        "  - `20.00 – 49.99`: **Moderate**",
        "  - `50.00 – 79.99`: **High**",
        "  - `80.00 – 100.00`: **Critical**",
        f"- Note: {RISK_DISCLAIMER}",
        "",
        "## Verified Representative Predictions",
        "",
        "| Ground Truth | Predicted Class | Confidence | P(benign) | Risk Score | Risk Level | Top SHAP Driver |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for e in example_outputs:
        r = e["engine_response"]
        top_f = r["explanation"]["top_features"][0]
        md_lines.append(
            f"| `{e['ground_truth']['class_name']}` | `{r['prediction']['class_name']}` | "
            f"{r['prediction']['confidence']:.4f} | {r['probabilities']['benign']:.4f} | "
            f"**{r['risk']['score']:.2f}** | **{r['risk']['level']}** | "
            f"`{top_f['feature']}` (`{top_f['shap_value']:+.4f}`) |"
        )
    md_lines += [
        "",
        "## Integrity Check",
        f"- Phase 5 model SHA-256 unchanged: **{model_unchanged}** (`{sha_before[:16]}...`)",
        "- Feature count & order verified against trained model: **24 scheme-agnostic features**",
    ]
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"      Model unchanged (SHA-256): {model_unchanged}")
    print(f"      Saved examples   -> {examples_path}")
    print(f"      Saved diagnostic -> {diag_path}")
    print(f"      Saved summary    -> {summary_path}")
    print("=" * 68)


if __name__ == "__main__":
    try:
        run_verification()
    except Exception as exc:
        print(f"\n[ERROR] Phase 7 verification failed: {exc}", file=sys.stderr)
        sys.exit(1)
