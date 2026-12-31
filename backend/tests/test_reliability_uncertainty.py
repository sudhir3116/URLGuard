"""
Unit & integration tests for Phase 9: Probability Calibration, Uncertain Verdict,
SHAP Explanations Across Cases, and API Schema Compatibility.

Run from `backend/`:
    python -m unittest tests/test_reliability_uncertainty.py -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models.scan import serialize_scan  # noqa: E402
from app.schemas.scan import ScanResponse  # noqa: E402
from ml.explainability import CLASS_NAMES, MODEL_PATH, PHASE6_DIR, file_sha256  # noqa: E402
from ml.prediction_engine import (  # noqa: E402
    CALIBRATED_MODEL_PATH,
    CALIBRATION_CONFIG_PATH,
    UNCERTAIN_LABEL,
    get_prediction_engine,
)

RF_HOSTNAME_PATH = BACKEND_DIR / "models" / "phase5" / "random_forest_hostname.joblib"


class TestReliabilityAndUncertainty(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sha_canonical_before = file_sha256(MODEL_PATH)
        cls.sha_hostname_before = file_sha256(RF_HOSTNAME_PATH)
        cls.engine = get_prediction_engine()
        with (PHASE6_DIR / "example_explanations.json").open("r", encoding="utf-8") as f:
            cls.phase6_examples = json.load(f)

    @classmethod
    def tearDownClass(cls) -> None:
        assert cls.sha_canonical_before == file_sha256(MODEL_PATH)
        assert cls.sha_hostname_before == file_sha256(RF_HOSTNAME_PATH)

    def test_calibration_artifacts_loaded(self) -> None:
        self.assertTrue(CALIBRATED_MODEL_PATH.exists())
        self.assertTrue(CALIBRATION_CONFIG_PATH.exists())
        self.assertIsNotNone(self.engine.calibrator)

    def test_uncertain_verdict_and_threshold_behavior(self) -> None:
        url = "https://www.google.com/search?q=python"
        # Force abstention with threshold=0.9999
        abstained_res = self.engine.predict(
            url, top_k=5, include_explanation=True, confidence_threshold=0.9999
        )
        self.assertEqual(abstained_res["verdict"], UNCERTAIN_LABEL)
        self.assertTrue(abstained_res["abstained"])
        self.assertIsNotNone(abstained_res["uncertainty_note"])
        self.assertIn(abstained_res["prediction"]["class_name"], CLASS_NAMES.values())
        self.assertEqual(len(abstained_res["explanation"]["top_features"]), 5)

        # Force definitive verdict with threshold=0.0
        definitive_res = self.engine.predict(
            url, top_k=5, include_explanation=True, confidence_threshold=0.0
        )
        self.assertEqual(
            definitive_res["verdict"], definitive_res["prediction"]["class_name"]
        )
        self.assertFalse(definitive_res["abstained"])
        self.assertIsNone(definitive_res["uncertainty_note"])

    def test_shap_example_com_false_positive(self) -> None:
        res = self.engine.predict(
            "https://example.com",
            top_k=5,
            include_explanation=True,
            use_calibration=False,
        )
        self.assertEqual(res["prediction"]["class_name"], "phishing")
        top_names = [f["feature"] for f in res["explanation"]["top_features"][:3]]
        self.assertEqual(top_names, ["path_length", "slash_count", "url_length"])

    def test_shap_benign_and_malicious_predictions(self) -> None:
        benign_url = self.phase6_examples[0]["explanation"]["url"]
        malicious_url = self.phase6_examples[3]["explanation"]["url"]
        for url in (benign_url, malicious_url):
            res = self.engine.predict(url, top_k=5, include_explanation=True)
            self.assertEqual(len(res["explanation"]["top_features"]), 5)
            self.assertAlmostEqual(sum(res["probabilities"].values()), 1.0, places=3)

    def test_shap_for_false_negative_style_url(self) -> None:
        # A benign-looking URL with long clean path that still receives valid SHAP
        res = self.engine.predict(
            "http://example.org/2019/05/news/article-index.html?page=1",
            top_k=5,
            include_explanation=True,
        )
        self.assertEqual(len(res["explanation"]["top_features"]), 5)

    def test_invalid_urls_rejected(self) -> None:
        for bad in ("", "   ", None, "x" * 5000):
            with self.assertRaises(ValueError):
                self.engine.predict(bad)

    def test_api_schema_compatibility_legacy_and_new(self) -> None:
        legacy_dict = {
            "id": "10",
            "user_id": "1",
            "url": "https://example.com",
            "predicted_class": "phishing",
            "confidence": 0.79,
            "probabilities": {"benign": 0.01, "defacement": 0.0, "malware": 0.2, "phishing": 0.79},
            "risk_score": 99.0,
            "risk_level": "Critical",
            "explanation": {"method": "SHAP", "top_features": []},
            "created_at": "2026-12-31T00:00:00+00:00",
        }
        serialized = serialize_scan(legacy_dict)
        validated = ScanResponse(**serialized)
        self.assertEqual(validated.verdict, "phishing")
        self.assertFalse(validated.abstained)


if __name__ == "__main__":
    unittest.main()
