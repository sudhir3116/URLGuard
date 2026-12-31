"""Pydantic request and response schemas for URL scan endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class ScanCreateRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=4096)
    include_explanation: bool = Field(
        default=True,
        description="Set false for a faster scan without SHAP explanation computation.",
    )
    top_k: int = Field(default=5, ge=1, le=24)
    confidence_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional abstention threshold; predictions below this confidence return verdict='Uncertain'.",
    )

    @field_validator("url")
    @classmethod
    def check_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("URL cannot be empty or whitespace-only.")
        return cleaned


class URLComponentFeature(BaseModel):
    feature: str
    value: float
    shap_value: float
    effect: str


class URLComponentItem(BaseModel):
    type: str
    value: str
    risk_indicator: str = "neutral"
    total_shap: float = 0.0
    contributing_features: List[URLComponentFeature] = Field(default_factory=list)


class GlobalFeatureItem(BaseModel):
    feature: str
    value: float
    shap_value: float
    effect: str
    is_global_lexical: bool = True


class ScanResponse(BaseModel):
    id: str
    user_id: str
    url: str
    predicted_class: str
    verdict: str = "Uncertain"
    abstained: bool = False
    confidence_threshold: float = 0.75
    calibrated: bool = False
    confidence: float
    probabilities: Dict[str, float]
    risk_score: float
    risk_level: str
    risk_note: str = (
        "Model-derived lexical risk indicator based on 100 * (1 - P(benign)), "
        "not a real-world probability of actual harm."
    )
    uncertainty_note: Optional[str] = None
    explanation: Dict[str, Any]
    url_components: List[URLComponentItem] = Field(default_factory=list)
    global_features: List[GlobalFeatureItem] = Field(default_factory=list)
    created_at: str


class ScanListResponse(BaseModel):
    items: List[ScanResponse]
    total: int
    skip: int
    limit: int
