"""
Unit & integration tests for Phase 7: Intelligent URL Risk Scoring.

Run from `backend/`:
    python -m unittest tests/test_prediction_engine.py -v
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.explainability import CLASS_NAMES, MODEL_PATH, PHASE6_DIR, file_sha256  # noqa: E402
from ml.features import PRIMARY_FEATURE_NAMES  # noqa: E402
from ml.prediction_engine import (  # noqa: E402
    MAX_URL_LENGTH,
    RISK_METHOD,
    classify_risk_level,
    compute_risk_assessment,
    get_prediction_engine,
    validate_url_input,
)


class TestURLPredictionEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sha_before = file_sha256(MODEL_PATH)
        cls.engine = get_prediction_engine()
        with (PHASE6_DIR / "example_explanations.json").open("r", encoding="utf-8") as f:
            cls.phase6_examples = json.load(f)

    @classmethod
    def tearDownClass(cls) -> None:
        sha_after = file_sha256(MODEL_PATH)
        assert cls.sha_before == sha_after, "Phase 5 model artifact was modified!"

    def test_singleton_engine_reuse(self) -> None:
        second = get_prediction_engine()
        self.assertIs(self.engine, second)

    def test_feature_order_matches_trained_model(self) -> None:
        self.assertEqual(self.engine.feature_names, list(PRIMARY_FEATURE_NAMES))
        if hasattr(self.engine.model, "feature_names_in_"):
            self.assertEqual(
                list(self.engine.model.feature_names_in_),
                list(PRIMARY_FEATURE_NAMES),
            )

    def test_risk_level_thresholds(self) -> None:
        cases = [
            (0.0, "Low"),
            (19.0, "Low"),
            (19.99, "Low"),
            (20.0, "Moderate"),
            (49.0, "Moderate"),
            (49.99, "Moderate"),
            (50.0, "High"),
            (79.0, "High"),
            (79.99, "High"),
            (80.0, "Critical"),
            (100.0, "Critical"),
        ]
        for score, expected in cases:
            self.assertEqual(classify_risk_level(score), expected, f"score={score}")

    def test_risk_score_clamping(self) -> None:
        low_clamped = compute_risk_assessment(1.25)   # raw = -25 -> clamped 0
        high_clamped = compute_risk_assessment(-0.2)  # raw = 120 -> clamped 100
        self.assertEqual(low_clamped["score"], 0.0)
        self.assertEqual(low_clamped["level"], "Low")
        self.assertEqual(high_clamped["score"], 100.0)
        self.assertEqual(high_clamped["level"], "Critical")
        self.assertEqual(low_clamped["method"], RISK_METHOD)

    def test_invalid_and_empty_urls_rejected(self) -> None:
        bad_inputs = [None, "", "   ", "\r\n\t", 12345, ["http://example.com"], "a" * (MAX_URL_LENGTH + 1)]
        for bad in bad_inputs:
            with self.assertRaises(ValueError):
                validate_url_input(bad)
            with self.assertRaises(ValueError):
                self.engine.predict(bad)

    def test_representative_four_class_predictions(self) -> None:
        """
        Test real dataset URLs representing all 4 ground-truth classes.
        Distinguishes ground-truth labels from model predictions.
        """
        self.assertEqual(len(self.phase6_examples), 4)
        for item in self.phase6_examples:
            url = item["explanation"]["url"]
            gt_class = item["ground_truth_class"]
            res = self.engine.predict(url, top_k=5, include_explanation=True)

            # Structure checks
            self.assertIn("url", res)
            self.assertIn("prediction", res)
            self.assertIn("probabilities", res)
            self.assertIn("risk", res)
            self.assertIn("explanation", res)

            # Valid class & probability sum ~= 1
            pred_name = res["prediction"]["class_name"]
            self.assertIn(pred_name, CLASS_NAMES.values())
            probs = res["probabilities"]
            self.assertEqual(set(probs.keys()), set(CLASS_NAMES.values()))
            self.assertAlmostEqual(sum(probs.values()), 1.0, places=3)

            # Risk score range & consistency with P(benign)
            score = res["risk"]["score"]
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 100.0)
            expected_score = round(max(0.0, min(100.0, 100.0 * (1.0 - probs["benign"]))), 2)
            self.assertAlmostEqual(score, expected_score, places=2)
            self.assertEqual(res["risk"]["level"], classify_risk_level(score))

            # SHAP explanation block
            self.assertEqual(res["explanation"]["method"], "SHAP")
            self.assertEqual(len(res["explanation"]["top_features"]), 5)
            for feat in res["explanation"]["top_features"]:
                self.assertIn(feat["feature"], PRIMARY_FEATURE_NAMES)
                self.assertTrue(math.isfinite(feat["shap_value"]))
                self.assertTrue(math.isfinite(feat["value"]))

            # Verify GT label was clearly recorded separately
            self.assertIn(gt_class, CLASS_NAMES.values())

    def test_prediction_without_explanation_matches_probabilities(self) -> None:
        url = "http://192.168.1.10:8080/drop/payload.exe"
        with_exp = self.engine.predict(url, include_explanation=True)
        no_exp = self.engine.predict(url, include_explanation=False)
        self.assertEqual(with_exp["prediction"], no_exp["prediction"])
        self.assertEqual(with_exp["probabilities"], no_exp["probabilities"])
        self.assertEqual(with_exp["risk"]["score"], no_exp["risk"]["score"])
        self.assertEqual(no_exp["explanation"]["top_features"], [])


if __name__ == "__main__":
    unittest.main()
