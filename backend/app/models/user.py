"""SQLAlchemy 2.x User ORM model and safe serializer."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List

from sqlalchemy import DateTime, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.mysql import Base

if TYPE_CHECKING:
    from app.models.scan import Scan


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    email: Mapped[str] = mapped_column(String(255), nullable=False, unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    scans: Mapped[List["Scan"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


def serialize_user(user: User | Dict[str, Any]) -> Dict[str, Any]:
    """Convert a User ORM object (or dict) into a safe API dict (never exposes password_hash)."""
    if isinstance(user, dict):
        created_at = user.get("created_at")
        created_at_iso = (
            created_at.isoformat() if isinstance(created_at, datetime) else str(created_at)
        )
        return {
            "id": str(user.get("id")),
            "name": user["name"],
            "email": user["email"],
            "created_at": created_at_iso,
        }

    created_at_iso = (
        user.created_at.isoformat()
        if isinstance(user.created_at, datetime)
        else str(user.created_at)
    )
    return {
        "id": str(user.id),
        "name": user.name,
        "email": user.email,
        "created_at": created_at_iso,
    }
