"""Protected URL scan & scan-history routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.rate_limit import make_rate_limiter
from app.database.mysql import get_db
from app.dependencies.auth import get_current_user
from app.models.user import User
from app.schemas.scan import ScanCreateRequest, ScanListResponse, ScanResponse
from app.services.scan_service import (
    create_scan,
    delete_user_scan,
    get_ml_engine,
    get_user_scan,
    list_user_scans,
)

router = APIRouter(prefix="/api/scans", tags=["URL Scans"])
scan_rate_limit = make_rate_limiter(
    max_requests=settings.scan_rate_limit_per_minute,
    window_seconds=60,
    scope="scan",
)


@router.post(
    "",
    response_model=ScanResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(scan_rate_limit)],
    summary="Analyze a URL with ML risk scoring and optional SHAP explanation",
)
async def scan_url(
    payload: ScanCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    engine: Any = Depends(get_ml_engine),
) -> ScanResponse:
    result = await create_scan(
        db=db,
        user_id=current_user.id,
        url=payload.url,
        include_explanation=payload.include_explanation,
        top_k=payload.top_k,
        engine=engine,
        confidence_threshold=payload.confidence_threshold,
    )
    return ScanResponse(**result)


@router.get(
    "",
    response_model=ScanListResponse,
    status_code=status.HTTP_200_OK,
    summary="List the authenticated user's scan history",
)
def get_scan_history(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ScanListResponse:
    items, total = list_user_scans(
        db=db,
        user_id=current_user.id,
        skip=skip,
        limit=limit,
    )
    return ScanListResponse(
        items=[ScanResponse(**item) for item in items],
        total=total,
        skip=skip,
        limit=limit,
    )


@router.get(
    "/{scan_id}",
    response_model=ScanResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve a specific scan owned by the authenticated user",
)
def get_scan_by_id(
    scan_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ScanResponse:
    result = get_user_scan(db=db, user_id=current_user.id, scan_id=scan_id)
    return ScanResponse(**result)


@router.delete(
    "/{scan_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a specific scan owned by the authenticated user",
)
def delete_scan_by_id(
    scan_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    delete_user_scan(db=db, user_id=current_user.id, scan_id=scan_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
