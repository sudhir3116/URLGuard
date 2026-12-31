"""
Unit & integration tests for URL X-ray component parsing and SHAP mapping.

Run from `backend/`:
    python -m unittest tests/test_url_xray.py -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.prediction_engine import get_prediction_engine  # noqa: E402
from ml.url_xray import GLOBAL_FEATURE_NAMES, build_url_xray, parse_url_components  # noqa: E402


class TestURLXray(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = get_prediction_engine()

    def test_parse_http_https_subdomain_path_query(self) -> None:
        comps = parse_url_components(
            "http://secure-login-verify-account.example.com/login.php?token=123"
        )
        types = [c["type"] for c in comps]
        values = [c["value"] for c in comps]
        self.assertEqual(types, ["scheme", "subdomain", "domain", "path", "query"])
        self.assertEqual(
            values,
            ["http://", "secure-login-verify-account.", "example.com", "/login.php", "?token=123"],
        )

        https_comps = parse_url_components("https://example.com")
        self.assertEqual(
            [(c["type"], c["value"]) for c in https_comps],
            [("scheme", "https://"), ("domain", "example.com")],
        )

    def test_parse_ipv4_port_no_path_no_query(self) -> None:
        comps = parse_url_components("192.168.1.1:8080")
        self.assertEqual(
            [(c["type"], c["value"]) for c in comps],
            [("domain", "192.168.1.1"), ("port", ":8080")],
        )

    def test_parse_unicode_idn_and_malformed_urls(self) -> None:
        idn = parse_url_components("https://münchen.de/über?q=1")
        self.assertEqual(idn[1], {"type": "domain", "value": "münchen.de"})

        malformed = parse_url_components("http://[::1/bad")
        self.assertTrue(len(malformed) >= 1)
        self.assertEqual(parse_url_components("   "), [])

    def test_shap_mapping_positive_negative_and_global_separation(self) -> None:
        res = self.engine.predict(
            "http://secure-login-verify-account.example.com/login.php?token=123",
            top_k=5,
            include_explanation=True,
        )
        self.assertIn("url_components", res)
        self.assertIn("global_features", res)

        comp_feature_names = {
            f["feature"]
            for c in res["url_components"]
            for f in c["contributing_features"]
        }
        global_names = {g["feature"] for g in res["global_features"]}

        # Global whole-URL features must never appear inside url_components
        self.assertTrue(comp_feature_names.isdisjoint(GLOBAL_FEATURE_NAMES))
        self.assertIn("url_length", global_names)
        self.assertIn("url_entropy", global_names)
        self.assertIn("special_char_count", global_names)

        # Scheme has no mapped features (model is scheme-agnostic)
        scheme_comp = next(c for c in res["url_components"] if c["type"] == "scheme")
        self.assertEqual(scheme_comp["contributing_features"], [])
        self.assertEqual(scheme_comp["risk_indicator"], "neutral")

    def test_benign_vs_malicious_risk_indicator_direction(self) -> None:
        sample_contribs = [
            {"feature": "path_length", "value": 15.0, "shap_value": 0.12, "direction": "increases_probability"},
            {"feature": "hostname_hyphen_count", "value": 0.0, "shap_value": -0.04, "direction": "decreases_probability"},
            {"feature": "url_length", "value": 30.0, "shap_value": 0.03, "direction": "increases_probability"},
        ]
        mal_xray = build_url_xray("https://example.com/login/auth", "phishing", sample_contribs)
        path_mal = next(c for c in mal_xray["url_components"] if c["type"] == "path")
        self.assertEqual(path_mal["risk_indicator"], "suspicious")

        ben_xray = build_url_xray("https://example.com/login/auth", "benign", sample_contribs)
        path_ben = next(c for c in ben_xray["url_components"] if c["type"] == "path")
        self.assertEqual(path_ben["risk_indicator"], "protective")

    def test_missing_explanation_handled_gracefully(self) -> None:
        res = self.engine.predict(
            "https://example.com/path",
            top_k=5,
            include_explanation=False,
        )
        self.assertTrue(len(res["url_components"]) >= 2)
        self.assertEqual(res["global_features"], [])
        for comp in res["url_components"]:
            self.assertEqual(comp["risk_indicator"], "neutral")
            self.assertEqual(comp["contributing_features"], [])


if __name__ == "__main__":
    unittest.main()
