"""
Reusable Lexical and Statistical URL Feature Extractor.

Serves as the single source of truth for both batch dataset feature extraction
and future single-URL FastAPI inference (zero training/serving skew).

Design principles:
  - Pure string/regex parsing: NEVER performs DNS lookups or HTTP requests.
  - Zero target-label leakage: uses only the URL string itself.
  - Scheme-agnostic primary scope: strips leading http://, https://, and
    optional leading www. so models do not memorize collection artifacts.
  - Optional scheme-inclusive ablation features kept strictly separate.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants & Feature Catalog
# ---------------------------------------------------------------------------
SUSPICIOUS_KEYWORDS: tuple[str, ...] = (
    "login",
    "signin",
    "verify",
    "secure",
    "account",
    "update",
    "bank",
    "confirm",
    "password",
    "wallet",
    "paypal",
    "ebay",
    "billing",
    "support",
    "cmd",
    "exe",
    "zip",
    "download",
    "admin",
    "wp-admin",
)

SPECIAL_CHAR_REGEX = re.compile(r"[@?=&%_~!$*,+;]")
PERCENT_ENC_REGEX = re.compile(r"%[0-9a-fA-F]{2}")
SCHEME_REGEX = re.compile(r"(?i)^([a-z][a-z0-9+.\-]*)://")
WWW_PREFIX_REGEX = re.compile(r"(?i)^(?:[a-z][a-z0-9+.\-]*://)?www\.")
IPV4_REGEX = re.compile(r"^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$")
PORT_REGEX = re.compile(r":(\d{1,5})$")
KEYWORD_REGEX = re.compile(
    "(?:" + "|".join(re.escape(kw) for kw in SUSPICIOUS_KEYWORDS) + ")"
)

PRIMARY_FEATURE_NAMES: tuple[str, ...] = (
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "dot_count",
    "hyphen_count",
    "hostname_hyphen_count",
    "subdomain_count",
    "path_depth",
    "query_param_count",
    "tld_length",
    "digit_count",
    "digit_ratio",
    "special_char_count",
    "uppercase_count",
    "uppercase_ratio",
    "percent_encoded_count",
    "slash_count",
    "is_ipv4_host",
    "has_at_symbol",
    "has_double_slash_in_path",
    "has_port",
    "url_entropy",
    "suspicious_keyword_count",
)

SCHEME_ABLATION_FEATURE_NAMES: tuple[str, ...] = (
    "has_scheme",
    "is_http",
    "is_https",
    "has_www_prefix",
)

FEATURE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "url_length": {"group": "length", "description": "Total character length of the scheme-agnostic URL."},
    "hostname_length": {"group": "length", "description": "Length of the normalized hostname (without port/userinfo)."},
    "path_length": {"group": "length", "description": "Length of the URL path segment before query/fragment."},
    "query_length": {"group": "length", "description": "Length of the query string after '?' and before '#'."},
    "dot_count": {"group": "structure", "description": "Total number of '.' characters in the scheme-agnostic URL."},
    "hyphen_count": {"group": "structure", "description": "Total number of '-' characters in the scheme-agnostic URL."},
    "hostname_hyphen_count": {"group": "structure", "description": "Number of '-' characters inside the hostname (brand-spoofing cue)."},
    "subdomain_count": {"group": "structure", "description": "Number of subdomain labels beyond the base domain (0 for IPv4 or apex)."},
    "path_depth": {"group": "structure", "description": "Number of non-empty path segments separated by '/'."},
    "query_param_count": {"group": "structure", "description": "Estimated number of query parameters (0 if no '?')."},
    "tld_length": {"group": "structure", "description": "Length of the top-level domain label (0 for IPv4 or single-label host)."},
    "digit_count": {"group": "composition", "description": "Count of ASCII digits (0-9) in the scheme-agnostic URL."},
    "digit_ratio": {"group": "composition", "description": "Proportion of characters that are digits."},
    "special_char_count": {"group": "composition", "description": "Count of special delimiter/obfuscation symbols (@?=&%_~!$*,+;)."},
    "uppercase_count": {"group": "composition", "description": "Count of uppercase ASCII letters (A-Z)."},
    "uppercase_ratio": {"group": "composition", "description": "Proportion of characters that are uppercase ASCII letters."},
    "percent_encoded_count": {"group": "composition", "description": "Count of %XX hex-encoded escape sequences."},
    "slash_count": {"group": "composition", "description": "Total number of '/' characters in the scheme-agnostic URL."},
    "is_ipv4_host": {"group": "security", "description": "1 if hostname is a valid IPv4 address (0-255 octets), else 0."},
    "has_at_symbol": {"group": "security", "description": "1 if '@' appears in the URL (userinfo deception), else 0."},
    "has_double_slash_in_path": {"group": "security", "description": "1 if '//' appears after the authority (redirect cue), else 0."},
    "has_port": {"group": "security", "description": "1 if an explicit numeric port (:digits) appears in authority, else 0."},
    "url_entropy": {"group": "security", "description": "Shannon entropy (bits/char) of the scheme-agnostic URL."},
    "suspicious_keyword_count": {"group": "security", "description": "Count of common phishing/malware keywords in lowercase URL."},
    "has_scheme": {"group": "scheme_ablation", "description": "1 if raw URL starts with http:// or https:// (known dataset bias)."},
    "is_http": {"group": "scheme_ablation", "description": "1 if raw URL starts with http:// (100% of defacement class)."},
    "is_https": {"group": "scheme_ablation", "description": "1 if raw URL starts with https://."},
    "has_www_prefix": {"group": "scheme_ablation", "description": "1 if raw URL starts with leading www. after optional scheme."},
}


# ---------------------------------------------------------------------------
# Pure-Python Helpers (Safe on Malformed URLs)
# ---------------------------------------------------------------------------
def strip_scheme_and_www(raw_url: str) -> str:
    """
    Safely strip leading whitespace, CR/LF/TAB, optional http(s):// scheme,
    and optional leading 'www.' while preserving path/query casing and slashes.
    """
    if not isinstance(raw_url, str):
        return ""
    cleaned = re.sub(r"[\r\n\t]", "", raw_url).strip()
    cleaned = re.sub(r"(?i)^https?://", "", cleaned)
    cleaned = re.sub(r"(?i)^www\.", "", cleaned)
    return cleaned


def is_valid_ipv4(host: str) -> bool:
    """Return True if `host` is a valid dotted-quad IPv4 address."""
    match = IPV4_REGEX.match(host)
    if not match:
        return False
    return all(0 <= int(octet) <= 255 for octet in match.groups())


def shannon_entropy(text: str) -> float:
    """Compute character-level Shannon entropy in bits per character."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def parse_url_parts(clean_url: str) -> tuple[str, str, str, int]:
    """
    Safely split a scheme-agnostic URL into (hostname, path, query, has_port)
    without raising on malformed IPv6 brackets, weird ports, or missing parts.
    """
    if not clean_url:
        return "", "", "", 0

    # Strip any non-http(s) explicit scheme (e.g. ftp://) for structural parsing only
    no_scheme = SCHEME_REGEX.sub("", clean_url)

    # Remove fragment (#...)
    no_frag = no_scheme.split("#", 1)[0]

    # Split query (?...)
    if "?" in no_frag:
        before_query, query = no_frag.split("?", 1)
    else:
        before_query, query = no_frag, ""

    # Split authority and path
    if "/" in before_query:
        authority, rest_path = before_query.split("/", 1)
        path = "/" + rest_path
    else:
        authority, path = before_query, ""

    # Strip userinfo (user:pass@host)
    if "@" in authority:
        authority = authority.rsplit("@", 1)[-1]

    # Handle bracketed IPv6 hostnames safely
    has_port = 0
    if authority.startswith("["):
        end_bracket = authority.find("]")
        if end_bracket != -1:
            host = authority[: end_bracket + 1].lower()
            remainder = authority[end_bracket + 1 :]
            if PORT_REGEX.match(remainder):
                has_port = 1
        else:
            host = authority.lower()
    else:
        port_match = PORT_REGEX.search(authority)
        if port_match:
            has_port = 1
            host = authority[: port_match.start()].lower()
        else:
            host = authority.lower()

    host = host.strip()
    if host.startswith("www."):
        host = host[4:]

    return host, path, query, has_port


def extract_single_url_features(
    raw_url: Any, include_scheme_features: bool = False
) -> dict[str, float]:
    """
    Extract lexical and structural features from a single URL string.
    Safe on None, non-strings, empty strings, and malformed URLs.
    """
    raw_str = "" if raw_url is None else str(raw_url)
    raw_str = re.sub(r"[\r\n\t]", "", raw_str).strip()
    s = strip_scheme_and_www(raw_str)

    url_len = len(s)
    host, path, query, has_port = parse_url_parts(s)
    ipv4 = 1 if is_valid_ipv4(host) else 0

    host_labels = [lbl for lbl in host.split(".") if lbl]
    if ipv4 or len(host_labels) <= 1:
        subdomain_count = 0
        tld_length = 0
    else:
        subdomain_count = max(0, len(host_labels) - 2)
        tld_length = len(host_labels[-1])

    path_segments = [seg for seg in path.split("/") if seg]
    query_param_count = (query.count("&") + 1) if query else 0

    digit_count = sum(ch.isdigit() for ch in s)
    upper_count = sum("A" <= ch <= "Z" for ch in s)
    special_count = len(SPECIAL_CHAR_REGEX.findall(s))
    pct_encoded = len(PERCENT_ENC_REGEX.findall(s))
    kw_count = len(KEYWORD_REGEX.findall(s.lower()))

    denom = float(url_len) if url_len > 0 else 1.0
    after_host = path + (("?" + query) if query else "")

    features: dict[str, float] = {
        "url_length": float(url_len),
        "hostname_length": float(len(host)),
        "path_length": float(len(path)),
        "query_length": float(len(query)),
        "dot_count": float(s.count(".")),
        "hyphen_count": float(s.count("-")),
        "hostname_hyphen_count": float(host.count("-")),
        "subdomain_count": float(subdomain_count),
        "path_depth": float(len(path_segments)),
        "query_param_count": float(query_param_count),
        "tld_length": float(tld_length),
        "digit_count": float(digit_count),
        "digit_ratio": round(digit_count / denom, 6),
        "special_char_count": float(special_count),
        "uppercase_count": float(upper_count),
        "uppercase_ratio": round(upper_count / denom, 6),
        "percent_encoded_count": float(pct_encoded),
        "slash_count": float(s.count("/")),
        "is_ipv4_host": float(ipv4),
        "has_at_symbol": float(1 if "@" in s else 0),
        "has_double_slash_in_path": float(1 if "//" in after_host else 0),
        "has_port": float(has_port),
        "url_entropy": round(shannon_entropy(s), 6),
        "suspicious_keyword_count": float(kw_count),
    }

    if include_scheme_features:
        raw_lower = raw_str.lower()
        is_http = 1.0 if raw_lower.startswith("http://") else 0.0
        is_https = 1.0 if raw_lower.startswith("https://") else 0.0
        features["has_scheme"] = 1.0 if (is_http or is_https) else 0.0
        features["is_http"] = is_http
        features["is_https"] = is_https
        features["has_www_prefix"] = 1.0 if WWW_PREFIX_REGEX.match(raw_str) else 0.0

    return features


def extract_features_dataframe(
    urls: pd.Series, include_scheme_features: bool = False
) -> pd.DataFrame:
    """
    Extract features for a Pandas Series of URLs using the exact same
    `extract_single_url_features` function to guarantee zero train/serve skew.
    """
    rows = [
        extract_single_url_features(u, include_scheme_features=include_scheme_features)
        for u in urls.tolist()
    ]
    feature_names = list(PRIMARY_FEATURE_NAMES)
    if include_scheme_features:
        feature_names.extend(SCHEME_ABLATION_FEATURE_NAMES)
    feat_df = pd.DataFrame(rows, columns=feature_names, dtype=np.float32)
    return feat_df
