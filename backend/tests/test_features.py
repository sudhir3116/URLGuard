"""
Unit tests for lexical & statistical URL feature extraction.

Run from `backend/`:
    python -m unittest tests/test_features.py -v
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.features import (  # noqa: E402
    PRIMARY_FEATURE_NAMES,
    SCHEME_ABLATION_FEATURE_NAMES,
    extract_features_dataframe,
    extract_single_url_features,
    is_valid_ipv4,
    shannon_entropy,
    strip_scheme_and_www,
)


class TestURLFeatureExtraction(unittest.TestCase):
    def test_scheme_agnostic_invariance(self) -> None:
        """Primary features must be identical regardless of http/https/www."""
        variants = [
            "example.com/login/verify?id=123",
            "http://example.com/login/verify?id=123",
            "https://www.example.com/login/verify?id=123",
            "HTTP://WWW.example.com/login/verify?id=123",
        ]
        baseline = extract_single_url_features(variants[0], include_scheme_features=False)
        for v in variants[1:]:
            feats = extract_single_url_features(v, include_scheme_features=False)
            self.assertEqual(baseline, feats)

    def test_scheme_inclusive_ablation_features(self) -> None:
        """Ablation features must distinguish http, https, none, and www."""
        f_none = extract_single_url_features("example.com", include_scheme_features=True)
        f_http = extract_single_url_features("http://www.example.com", include_scheme_features=True)
        f_https = extract_single_url_features("https://example.com", include_scheme_features=True)

        self.assertEqual(f_none["has_scheme"], 0.0)
        self.assertEqual(f_none["is_http"], 0.0)
        self.assertEqual(f_none["is_https"], 0.0)
        self.assertEqual(f_none["has_www_prefix"], 0.0)

        self.assertEqual(f_http["has_scheme"], 1.0)
        self.assertEqual(f_http["is_http"], 1.0)
        self.assertEqual(f_http["is_https"], 0.0)
        self.assertEqual(f_http["has_www_prefix"], 1.0)

        self.assertEqual(f_https["has_scheme"], 1.0)
        self.assertEqual(f_https["is_http"], 0.0)
        self.assertEqual(f_https["is_https"], 1.0)
        self.assertEqual(f_https["has_www_prefix"], 0.0)

    def test_ipv4_and_port_malware_url(self) -> None:
        feats = extract_single_url_features("http://192.168.1.10:8080/drop/payload.exe")
        self.assertEqual(feats["is_ipv4_host"], 1.0)
        self.assertEqual(feats["has_port"], 1.0)
        self.assertEqual(feats["subdomain_count"], 0.0)
        self.assertEqual(feats["tld_length"], 0.0)
        self.assertEqual(feats["path_depth"], 2.0)
        self.assertGreaterEqual(feats["suspicious_keyword_count"], 1.0)

    def test_valid_ipv4_helper(self) -> None:
        self.assertTrue(is_valid_ipv4("8.8.8.8"))
        self.assertFalse(is_valid_ipv4("999.1.1.1"))
        self.assertFalse(is_valid_ipv4("example.com"))

    def test_phishing_deception_signals(self) -> None:
        url = "http://paypal-login.secure.example.co.uk/signin//confirm?user=a&token=%20x"
        feats = extract_single_url_features(url)
        self.assertEqual(feats["subdomain_count"], 3.0)
        self.assertEqual(feats["hostname_hyphen_count"], 1.0)
        self.assertEqual(feats["has_double_slash_in_path"], 1.0)
        self.assertEqual(feats["query_param_count"], 2.0)
        self.assertEqual(feats["percent_encoded_count"], 1.0)
        self.assertGreaterEqual(feats["suspicious_keyword_count"], 4.0)

    def test_at_symbol_and_userinfo(self) -> None:
        feats = extract_single_url_features("http://bank.com@evil.example/login")
        self.assertEqual(feats["has_at_symbol"], 1.0)
        self.assertEqual(feats["hostname_length"], len("evil.example"))

    def test_malformed_and_edge_case_urls_are_safe(self) -> None:
        edge_cases = [
            "",
            "   \t\r\n  ",
            None,
            "http://[invalid-ipv6/path",
            "ftp://files.example.org:21/archive.zip",
            "/",
            ":::",
            "a",
            "https://[::1]:8443/test",
        ]
        for case in edge_cases:
            feats = extract_single_url_features(case, include_scheme_features=True)
            self.assertEqual(
                len(feats),
                len(PRIMARY_FEATURE_NAMES) + len(SCHEME_ABLATION_FEATURE_NAMES),
            )
            for k, v in feats.items():
                self.assertTrue(math.isfinite(v), f"Non-finite value for {k} on {case!r}")

    def test_shannon_entropy(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)
        self.assertEqual(shannon_entropy("aaaaaa"), 0.0)
        self.assertGreater(shannon_entropy("a1b2c3d4"), shannon_entropy("aaabbb"))

    def test_strip_scheme_and_www_preserves_case(self) -> None:
        self.assertEqual(
            strip_scheme_and_www("https://www.Example.COM/SignIn.php?ID=AbC\n"),
            "Example.COM/SignIn.php?ID=AbC",
        )

    def test_batch_matches_single_url_extraction(self) -> None:
        urls = pd.Series([
            "example.com/home",
            "http://192.0.2.1:8080/a/b.exe",
            "https://www.sub.domain.org/path?x=1&y=2",
        ])
        batch_df = extract_features_dataframe(urls, include_scheme_features=True)
        expected_cols = list(PRIMARY_FEATURE_NAMES) + list(SCHEME_ABLATION_FEATURE_NAMES)
        self.assertEqual(list(batch_df.columns), expected_cols)
        self.assertEqual(len(batch_df), len(urls))

        for i, url in enumerate(urls):
            single = extract_single_url_features(url, include_scheme_features=True)
            for col in expected_cols:
                self.assertAlmostEqual(float(batch_df.loc[i, col]), single[col], places=5)


if __name__ == "__main__":
    unittest.main()
