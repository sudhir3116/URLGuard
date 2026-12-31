"""SQLAlchemy 2.x Scan ORM model and serializer."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.mysql import Base
from ml.url_xray import build_url_xray

if TYPE_CHECKING:
    from app.models.user import User


class Scan(Base):
    __tablename__ = "scans"
    __table_args__ = (
        Index("idx_scans_user_created_at", "user_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    url: Mapped[str] = mapped_column(Text, nullable=False)
    predicted_class: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    probabilities: Mapped[Dict[str, float]] = mapped_column(JSON, nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(32), nullable=False)
    explanation: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    user: Mapped["User"] = relationship(back_populates="scans")


def _extract_xray_fields(
    url: str, predicted_class: str, explanation: Dict[str, Any]
) -> Dict[str, Any]:
    xray = explanation.get("url_xray")
    if isinstance(xray, dict) and "url_components" in xray:
        return {
            "url_components": xray.get("url_components", []),
            "global_features": xray.get("global_features", []),
        }
    return build_url_xray(url=url, predicted_class=predicted_class, all_feature_contributions=None)


def serialize_scan(scan: Scan | Dict[str, Any]) -> Dict[str, Any]:
    """Convert a Scan ORM object (or dict) into an API-ready dictionary."""
    if isinstance(scan, dict):
        created_at = scan.get("created_at")
        created_at_iso = (
            created_at.isoformat() if isinstance(created_at, datetime) else str(created_at)
        )
        explanation = scan["explanation"] or {}
        rel = explanation.get("reliability", {})
        predicted_class = scan["predicted_class"]
        xray_fields = _extract_xray_fields(scan["url"], predicted_class, explanation)
        return {
            "id": str(scan.get("id")),
            "user_id": str(scan["user_id"]),
            "url": scan["url"],
            "predicted_class": predicted_class,
            "verdict": rel.get("verdict", predicted_class),
            "abstained": bool(rel.get("abstained", False)),
            "confidence_threshold": float(rel.get("confidence_threshold", 0.75)),
            "calibrated": bool(rel.get("calibrated", False)),
            "confidence": float(scan["confidence"]),
            "probabilities": scan["probabilities"],
            "risk_score": float(scan["risk_score"]),
            "risk_level": scan["risk_level"],
            "risk_note": rel.get(
                "risk_note",
                "Model-derived lexical risk indicator based on 100 * (1 - P(benign)), not a real-world probability of actual harm.",
            ),
            "uncertainty_note": rel.get("uncertainty_note"),
            "explanation": explanation,
            "url_components": xray_fields["url_components"],
            "global_features": xray_fields["global_features"],
            "created_at": created_at_iso,
        }

    created_at_iso = (
        scan.created_at.isoformat()
        if isinstance(scan.created_at, datetime)
        else str(scan.created_at)
    )
    explanation = scan.explanation or {}
    rel = explanation.get("reliability", {})
    xray_fields = _extract_xray_fields(scan.url, scan.predicted_class, explanation)
    return {
        "id": str(scan.id),
        "user_id": str(scan.user_id),
        "url": scan.url,
        "predicted_class": scan.predicted_class,
        "verdict": rel.get("verdict", scan.predicted_class),
        "abstained": bool(rel.get("abstained", False)),
        "confidence_threshold": float(rel.get("confidence_threshold", 0.75)),
        "calibrated": bool(rel.get("calibrated", False)),
        "confidence": float(scan.confidence),
        "probabilities": scan.probabilities,
        "risk_score": float(scan.risk_score),
        "risk_level": scan.risk_level,
        "risk_note": rel.get(
            "risk_note",
            "Model-derived lexical risk indicator based on 100 * (1 - P(benign)), not a real-world probability of actual harm.",
        ),
        "uncertainty_note": rel.get("uncertainty_note"),
        "explanation": explanation,
        "url_components": xray_fields["url_components"],
        "global_features": xray_fields["global_features"],
        "created_at": created_at_iso,
    }
