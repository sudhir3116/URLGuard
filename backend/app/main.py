"""
FastAPI application entrypoint for Malicious URL Detection API.

Start from `backend/`:
    uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.database.mysql import close_database, init_database, ping_database
from app.routers import auth, scans
from ml.prediction_engine import get_prediction_engine

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_database()
    if settings.warmup_ml_on_startup:
        try:
            get_prediction_engine()
            logger.info("ML prediction engine warmed up successfully.")
        except Exception as exc:
            logger.warning("ML engine warm-up deferred: %s", exc)
    yield
    await close_database()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "REST API for four-class malicious URL detection (benign, defacement, "
        "malware, phishing) with SHAP explainability, model-derived risk scoring, "
        "JWT authentication, and planned MySQL scan history."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def safe_global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Prevent internal stack traces or secrets from leaking in API responses."""
    logger.exception("Unhandled server error: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal server error occurred."},
    )


@app.get("/", tags=["Status"], summary="API status")
async def root() -> Dict[str, Any]:
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", tags=["Status"], summary="Service health check")
async def health_check() -> Dict[str, Any]:
    db_ok = await ping_database()
    return {
        "status": "healthy" if db_ok else "degraded",
        "database": "connected" if db_ok else "not_configured",
    }


app.include_router(auth.router)
app.include_router(scans.router)
