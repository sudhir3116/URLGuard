"""
Unit & integration tests for SHAP Explainable AI (Phase 6).

Run from `backend/`:
    python -m unittest tests/test_explainability.py -v
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.explainability import (  # noqa: E402
    CLASS_NAMES,
    MODEL_PATH,
    URLShapExplainer,
    file_sha256,
)
from ml.features import PRIMARY_FEATURE_NAMES, extract_single_url_features  # noqa: E402


class TestURLShapExplainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sha_before = file_sha256(MODEL_PATH)
        cls.explainer = URLShapExplainer()

    @classmethod
    def tearDownClass(cls) -> None:
        sha_after = file_sha256(MODEL_PATH)
        assert cls.sha_before == sha_after, "Phase 5 model file was modified!"

    def test_feature_names_and_classes_match_training(self) -> None:
        self.assertEqual(self.explainer.feature_names, list(PRIMARY_FEATURE_NAMES))
        self.assertEqual(self.explainer.model_classes, sorted(CLASS_NAMES.keys()))

    def test_explain_single_url_structure_and_finiteness(self) -> None:
        url = "http://192.168.1.10:8080/drop/payload.exe"
        result = self.explainer.explain_url(url, top_k=5, include_all_features=True)

        self.assertIn(result["predicted_class"], CLASS_NAMES.values())
        self.assertEqual(
            result["predicted_class_id"],
            [k for k, v in CLASS_NAMES.items() if v == result["predicted_class"]][0],
        )
        self.assertAlmostEqual(
            sum(result["class_probabilities"].values()), 1.0, places=4
        )
        self.assertEqual(len(result["top_features"]), 5)
        self.assertEqual(len(result["all_feature_contributions"]), 24)
        self.assertTrue(math.isfinite(result["predicted_probability"]))
        self.assertTrue(math.isfinite(result["base_value"]))
        self.assertLess(result["additivity_error"], 1e-3)

        # Verify top features are sorted descending by absolute SHAP contribution
        abs_vals = [f["abs_shap_value"] for f in result["top_features"]]
        self.assertEqual(abs_vals, sorted(abs_vals, reverse=True))

        # Verify feature values match shared extractor exactly
        expected_feats = extract_single_url_features(url, include_scheme_features=False)
        for item in result["top_features"]:
            self.assertIn(item["feature"], PRIMARY_FEATURE_NAMES)
            self.assertAlmostEqual(item["value"], expected_feats[item["feature"]], places=5)
            self.assertTrue(math.isfinite(item["shap_value"]))

    def test_explain_handles_malformed_url_safely(self) -> None:
        result = self.explainer.explain_url("http://[broken-ipv6/login?x=1", top_k=5)
        self.assertEqual(len(result["top_features"]), 5)
        self.assertTrue(math.isfinite(result["predicted_probability"]))

    def test_invalid_top_k_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.explainer.explain_url("example.com", top_k=0)
        with self.assertRaises(ValueError):
            self.explainer.explain_url("example.com", top_k=99)

    def test_all_four_classes_supported(self) -> None:
        sample_urls = [
            "en.wikipedia.org/wiki/Python_(programming_language)",
            "http://www.garage-pirenne.be/index.php?option=com_content&view=article&id=70",
            "http://192.168.1.10:8080/drop/payload.exe",
            "paypal-login.secure-verify-account.example.com/signin?user=1&token=abc",
        ]
        for u in sample_urls:
            res = self.explainer.explain_url(u, top_k=5)
            self.assertIn(res["predicted_class"], CLASS_NAMES.values())
            self.assertLess(res["additivity_error"], 1e-3)


if __name__ == "__main__":
    unittest.main()
