"""
MySQL + SQLAlchemy 2.x database engine and session management.

Connects to the existing local MySQL database configured via `backend/.env`.
Never drops or recreates the database.
"""

from __future__ import annotations

import logging
from typing import Generator, Optional

from fastapi import HTTPException, status
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """SQLAlchemy 2.x declarative base for relational models."""


class DatabaseManager:
    engine: Optional[Engine] = None
    session_factory: Optional[sessionmaker[Session]] = None


db_manager = DatabaseManager()


def _build_engine() -> Engine:
    url = settings.sqlalchemy_database_url
    kwargs: dict = {"pool_pre_ping": True}
    if not (isinstance(url, str) and url.startswith("sqlite")):
        kwargs.update({
            "pool_recycle": 3600,
            "pool_size": 5,
            "max_overflow": 10,
            "connect_args": {"connect_timeout": 5},
        })
    return create_engine(url, **kwargs)


def configure_database(engine: Optional[Engine] = None) -> None:
    """Initialize SQLAlchemy engine and sessionmaker."""
    db_manager.engine = engine or _build_engine()
    db_manager.session_factory = sessionmaker(
        bind=db_manager.engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )


async def init_database() -> bool:
    """
    Initialize the SQLAlchemy engine on FastAPI startup and verify connectivity.
    Returns True if reachable, False otherwise (never crashes startup).
    """
    if db_manager.engine is None:
        configure_database()

    try:
        assert db_manager.engine is not None
        with db_manager.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Connected to MySQL database '%s'.", settings.mysql_database)
        return True
    except SQLAlchemyError as exc:
        logger.warning("MySQL unavailable during startup: %s", exc)
        return False


async def close_database() -> None:
    """Dispose the SQLAlchemy connection pool on shutdown."""
    if db_manager.engine is not None:
        db_manager.engine.dispose()
        db_manager.engine = None
        db_manager.session_factory = None
        logger.info("MySQL connection pool disposed.")


async def ping_database() -> bool:
    """Check whether MySQL is currently reachable."""
    if db_manager.engine is None:
        return False
    try:
        with db_manager.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError:
        return False


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency yielding a SQLAlchemy Session per request.
    """
    if db_manager.session_factory is None:
        configure_database()

    if db_manager.session_factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is currently unavailable.",
        )

    session = db_manager.session_factory()
    try:
        yield session
    finally:
        session.close()
