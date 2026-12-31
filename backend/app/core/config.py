"""
Environment-based application configuration.

Loads variables from `backend/.env` when present. Never hardcodes JWT secrets
or database credentials in source code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from sqlalchemy.engine import URL

BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BACKEND_DIR / ".env")


def _parse_csv_list(raw: str, default: List[str]) -> List[str]:
    if not raw or not raw.strip():
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "Malicious URL Detection API")
    app_version: str = os.getenv("APP_VERSION", "1.0.0")
    environment: str = os.getenv("APP_ENV", "development")

    # MySQL configuration (credentials loaded from .env only)
    mysql_host: str = os.getenv("MYSQL_HOST", "localhost")
    mysql_port: int = int(os.getenv("MYSQL_PORT", "3306"))
    mysql_user: str = os.getenv("MYSQL_USER", "")
    mysql_password: str = os.getenv("MYSQL_PASSWORD", "")
    mysql_database: str = os.getenv("MYSQL_DATABASE", "malicious_url_detection")
    database_url_override: str = os.getenv("DATABASE_URL", "")

    jwt_secret_key: str = os.getenv("JWT_SECRET_KEY", "")
    jwt_algorithm: str = os.getenv("JWT_ALGORITHM", "HS256")
    jwt_access_token_expire_minutes: int = int(
        os.getenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "60")
    )

    cors_origins: List[str] = field(
        default_factory=lambda: _parse_csv_list(
            os.getenv("CORS_ORIGINS", ""),
            ["http://localhost:3000", "http://localhost:5173"],
        )
    )

    auth_rate_limit_per_minute: int = int(
        os.getenv("AUTH_RATE_LIMIT_PER_MINUTE", "20")
    )
    scan_rate_limit_per_minute: int = int(
        os.getenv("SCAN_RATE_LIMIT_PER_MINUTE", "30")
    )
    warmup_ml_on_startup: bool = (
        os.getenv("WARMUP_ML_ON_STARTUP", "false").lower() == "true"
    )

    @property
    def sqlalchemy_database_url(self) -> URL | str:
        """Build SQLAlchemy connection URL safely without exposing credentials."""
        if self.database_url_override:
            return self.database_url_override
        return URL.create(
            drivername="mysql+pymysql",
            username=self.mysql_user or None,
            password=self.mysql_password or None,
            host=self.mysql_host,
            port=self.mysql_port,
            database=self.mysql_database,
            query={"charset": "utf8mb4"},
        )

    def require_jwt_secret(self) -> str:
        if not self.jwt_secret_key or len(self.jwt_secret_key) < 16:
            raise RuntimeError(
                "JWT_SECRET_KEY is missing or too short (minimum 16 characters). "
                "Set it in your environment or backend/.env file."
            )
        return self.jwt_secret_key


settings = Settings()
