"""
URL scan orchestration service.

Integrates the existing Phase 7 `ml.prediction_engine.URLPredictionEngine`
(lazy singleton, zero duplicated ML/feature logic) with MySQL Scan persistence.
Runs CPU-bound inference off the asyncio event loop.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import anyio
from fastapi import HTTPException, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.scan import Scan, serialize_scan
from ml.prediction_engine import get_prediction_engine


def parse_scan_id(raw_id: str) -> int:
    """Validate and convert a string scan_id into a positive integer ID."""
    try:
        scan_id = int(raw_id)
        if scan_id <= 0:
            raise ValueError("ID must be positive.")
        return scan_id
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid scan_id format.",
        )


def get_ml_engine() -> Any:
    """FastAPI dependency returning the shared lazy singleton ML engine."""
    try:
        return get_prediction_engine()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "ML model artifacts are not available on the server. "
                f"{exc}"
            ),
        )


async def run_url_prediction(
    url: str,
    include_explanation: bool,
    top_k: int,
    engine: Any,
    confidence_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Execute ML prediction + risk scoring (+ optional SHAP) off the event loop."""
    try:
        kwargs: Dict[str, Any] = {
            "top_k": top_k,
            "include_explanation": include_explanation,
        }
        if confidence_threshold is not None:
            kwargs["confidence_threshold"] = confidence_threshold
        return await anyio.to_thread.run_sync(lambda: engine.predict(url, **kwargs))
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to analyze the submitted URL.",
        )


async def create_scan(
    db: Session,
    user_id: int,
    url: str,
    include_explanation: bool,
    top_k: int,
    engine: Any,
    confidence_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Run ML prediction + risk scoring (+ optional SHAP) and persist to MySQL."""
    prediction_result = await run_url_prediction(
        url=url,
        include_explanation=include_explanation,
        top_k=top_k,
        engine=engine,
        confidence_threshold=confidence_threshold,
    )

    pred_class = prediction_result["prediction"]["class_name"]
    explanation_payload = dict(prediction_result["explanation"])
    explanation_payload["reliability"] = {
        "verdict": prediction_result.get("verdict", pred_class),
        "abstained": bool(prediction_result.get("abstained", False)),
        "confidence_threshold": float(
            prediction_result.get("confidence_threshold", 0.75)
        ),
        "calibrated": bool(prediction_result.get("calibrated", False)),
        "risk_note": prediction_result["risk"].get("note", ""),
        "uncertainty_note": prediction_result.get("uncertainty_note"),
    }
    if "url_components" in prediction_result or "global_features" in prediction_result:
        explanation_payload["url_xray"] = {
            "url_components": prediction_result.get("url_components", []),
            "global_features": prediction_result.get("global_features", []),
        }

    scan = Scan(
        user_id=user_id,
        url=prediction_result["url"],
        predicted_class=prediction_result["prediction"]["class_name"],
        confidence=float(prediction_result["prediction"]["confidence"]),
        probabilities=prediction_result["probabilities"],
        risk_score=float(prediction_result["risk"]["score"]),
        risk_level=prediction_result["risk"]["level"],
        explanation=explanation_payload,
        created_at=datetime.now(timezone.utc),
    )

    try:
        db.add(scan)
        db.commit()
        db.refresh(scan)
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to save scan result to database.",
        )

    return serialize_scan(scan)


def list_user_scans(
    db: Session,
    user_id: int,
    skip: int = 0,
    limit: int = 20,
) -> Tuple[List[Dict[str, Any]], int]:
    """List scan records belonging strictly to the authenticated user."""
    try:
        base_q = db.query(Scan).filter(Scan.user_id == user_id)
        total = base_q.count()
        rows = (
            base_q.order_by(Scan.created_at.desc(), Scan.id.desc())
            .offset(skip)
            .limit(limit)
            .all()
        )
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is currently unavailable.",
        )
    return [serialize_scan(row) for row in rows], int(total)


def get_user_scan(
    db: Session,
    user_id: int,
    scan_id: str,
) -> Dict[str, Any]:
    """Retrieve a single scan record only if owned by the authenticated user."""
    sid = parse_scan_id(scan_id)
    try:
        scan = (
            db.query(Scan)
            .filter(Scan.id == sid, Scan.user_id == user_id)
            .first()
        )
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is currently unavailable.",
        )
    if scan is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Scan record not found.",
        )
    return serialize_scan(scan)


def delete_user_scan(
    db: Session,
    user_id: int,
    scan_id: str,
) -> None:
    """Delete a single scan record only if owned by the authenticated user."""
    sid = parse_scan_id(scan_id)
    try:
        scan = (
            db.query(Scan)
            .filter(Scan.id == sid, Scan.user_id == user_id)
            .first()
        )
        if scan is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Scan record not found.",
            )
        db.delete(scan)
        db.commit()
    except HTTPException:
        raise
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is currently unavailable.",
        )
