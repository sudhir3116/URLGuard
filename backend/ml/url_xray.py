"""
URL X-Ray: Safe URL component parsing and justified SHAP-to-component mapping.

Breaks a submitted URL into structural components (scheme, userinfo, subdomain,
domain, port, path, query, fragment) without making network requests, and maps
only technically justified lexical features from `ml.features` to each component.
Whole-URL features (e.g., url_length, url_entropy, special_char_count) remain
strictly in `global_features`.
"""

from __future__ import annotations

import re
from typing import Any, Iterable
from urllib.parse import urlsplit

from ml.features import is_valid_ipv4

# Features that describe the entire URL rather than a single component.
GLOBAL_FEATURE_NAMES: frozenset[str] = frozenset(
    {
        "url_length",
        "dot_count",
        "hyphen_count",
        "digit_count",
        "digit_ratio",
        "special_char_count",
        "uppercase_count",
        "uppercase_ratio",
        "percent_encoded_count",
        "slash_count",
        "url_entropy",
        "suspicious_keyword_count",
    }
)

# Minimum absolute aggregated SHAP value to highlight a component as non-neutral.
NEUTRAL_SHAP_EPSILON = 0.005

_SCHEME_PREFIX_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*://)(.*)$")


def parse_url_components(raw_url: str) -> list[dict[str, str]]:
    """
    Parse a URL into ordered visual components without network calls.
    Handles missing schemes, IPv4 addresses, ports, userinfo (@),
    internationalized (Unicode) domains, URLs without paths, and malformed inputs.
    """
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return []

    scheme_part = ""
    rest = cleaned
    scheme_match = _SCHEME_PREFIX_RE.match(cleaned)
    if scheme_match:
        scheme_part = scheme_match.group(1)
        rest = scheme_match.group(2)

    # Parse authority/path/query/fragment using urlsplit on a synthetic scheme if needed
    synthetic = f"http://{rest}" if not scheme_part else cleaned
    try:
        parsed = urlsplit(synthetic)
        netloc = parsed.netloc
        path = parsed.path or ""
        query = parsed.query or ""
        fragment = parsed.fragment or ""
    except ValueError:
        # Malformed URL fallback (e.g., invalid IPv6 brackets or port)
        parts = rest.split("/", 1)
        netloc = parts[0]
        tail = f"/{parts[1]}" if len(parts) > 1 else ""
        q_parts = tail.split("?", 1)
        path = q_parts[0]
        query = q_parts[1] if len(q_parts) > 1 else ""
        fragment = ""

    components: list[dict[str, str]] = []
    if scheme_part:
        components.append({"type": "scheme", "value": scheme_part})

    # Split netloc into userinfo@, host, :port
    userinfo_part = ""
    host_port = netloc
    if "@" in host_port:
        userinfo, host_port = host_port.rsplit("@", 1)
        userinfo_part = f"{userinfo}@"

    if userinfo_part:
        components.append({"type": "userinfo", "value": userinfo_part})

    host = host_port
    port_part = ""
    if host_port.startswith("["):
        # IPv6 literal [::1]:8080
        bracket_end = host_port.find("]")
        if bracket_end != -1:
            host = host_port[: bracket_end + 1]
            remainder = host_port[bracket_end + 1 :]
            if remainder.startswith(":"):
                port_part = remainder
    elif ":" in host_port:
        h_candidate, p_candidate = host_port.rsplit(":", 1)
        if p_candidate.isdigit() or p_candidate == "":
            host = h_candidate
            port_part = f":{p_candidate}" if p_candidate else ":"

    if host:
        if is_valid_ipv4(host) or host.startswith("[") or "." not in host:
            components.append({"type": "domain", "value": host})
        else:
            labels = [lbl for lbl in host.split(".") if lbl]
            if len(labels) >= 3:
                # Separate subdomain labels from base domain (last 2 labels)
                base_domain = ".".join(labels[-2:])
                subdomain = ".".join(labels[:-2])
                components.append({"type": "subdomain", "value": f"{subdomain}."})
                components.append({"type": "domain", "value": base_domain})
            else:
                components.append({"type": "domain", "value": host})

    if port_part:
        components.append({"type": "port", "value": port_part})
    if path:
        components.append({"type": "path", "value": path})
    if query:
        components.append({"type": "query", "value": f"?{query}"})
    elif "?" in cleaned and not query:
        components.append({"type": "query", "value": "?"})
    if fragment:
        components.append({"type": "fragment", "value": f"#{fragment}"})

    return components


def _classify_component_risk(
    total_shap: float,
    has_features: bool,
    predicted_class: str,
) -> str:
    if not has_features or abs(total_shap) <= NEUTRAL_SHAP_EPSILON:
        return "neutral"

    # SHAP values explain P(predicted_class).
    # For malicious classes, positive SHAP pushes toward malicious ("suspicious").
    # For benign class, positive SHAP pushes toward benign ("protective"),
    # while negative SHAP pushes away from benign ("suspicious").
    if predicted_class == "benign":
        return "protective" if total_shap > 0 else "suspicious"
    return "suspicious" if total_shap > 0 else "protective"


def build_url_xray(
    url: str,
    predicted_class: str,
    all_feature_contributions: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Combine parsed URL components with actual SHAP feature contributions.
    Features whose component is absent or that describe the whole URL are
    returned in `global_features`.
    """
    raw_components = parse_url_components(url)
    contrib_list = list(all_feature_contributions or [])
    contrib_by_name = {item["feature"]: item for item in contrib_list}

    present_types = {c["type"] for c in raw_components}
    has_subdomain = "subdomain" in present_types

    # Justified component -> feature mapping using only existing PRIMARY_FEATURE_NAMES
    component_feature_map: dict[str, list[str]] = {
        "scheme": [],  # Model is scheme-agnostic; no scheme features used
        "userinfo": ["has_at_symbol"],
        "subdomain": (
            ["subdomain_count", "hostname_hyphen_count"]
            if has_subdomain
            else []
        ),
        "domain": (
            ["hostname_length", "tld_length", "is_ipv4_host"]
            + ([] if has_subdomain else ["hostname_hyphen_count"])
            + ([] if "userinfo" in present_types else ["has_at_symbol"])
        ),
        "port": ["has_port"],
        "path": ["path_length", "path_depth", "has_double_slash_in_path"],
        "query": ["query_length", "query_param_count"],
        "fragment": [],
    }

    assigned_features: set[str] = set()
    url_components: list[dict[str, Any]] = []

    for comp in raw_components:
        ctype = comp["type"]
        mapped_names = component_feature_map.get(ctype, [])
        contributing_features: list[dict[str, Any]] = []

        for fname in mapped_names:
            if fname in contrib_by_name and fname not in assigned_features:
                item = contrib_by_name[fname]
                assigned_features.add(fname)
                contributing_features.append(
                    {
                        "feature": item["feature"],
                        "value": item["value"],
                        "shap_value": item["shap_value"],
                        "effect": item["direction"],
                    }
                )

        total_shap = round(
            sum(float(f["shap_value"]) for f in contributing_features), 6
        )
        risk_indicator = _classify_component_risk(
            total_shap=total_shap,
            has_features=bool(contributing_features),
            predicted_class=predicted_class,
        )

        url_components.append(
            {
                "type": ctype,
                "value": comp["value"],
                "risk_indicator": risk_indicator,
                "total_shap": total_shap,
                "contributing_features": contributing_features,
            }
        )

    global_features: list[dict[str, Any]] = []
    for item in contrib_list:
        fname = item["feature"]
        if fname not in assigned_features:
            global_features.append(
                {
                    "feature": fname,
                    "value": item["value"],
                    "shap_value": item["shap_value"],
                    "effect": item["direction"],
                    "is_global_lexical": fname in GLOBAL_FEATURE_NAMES,
                }
            )

    return {
        "url_components": url_components,
        "global_features": global_features,
    }
