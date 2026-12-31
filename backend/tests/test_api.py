"""
Automated API test suite for Phase 8 FastAPI + SQLAlchemy Backend.

Uses an isolated in-memory SQLite database (with foreign keys enabled) and a
deterministic fake ML engine via FastAPI dependency overrides so tests never
modify the local MySQL development database or reload the 650 MB Random Forest.

Run from `backend/`:
    venv311/bin/python -m unittest tests/test_api.py -v
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, Generator
from unittest.mock import AsyncMock, patch

os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-for-unit-tests-only-123456")
os.environ.setdefault("AUTH_RATE_LIMIT_PER_MINUTE", "100")
os.environ.setdefault("SCAN_RATE_LIMIT_PER_MINUTE", "100")

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine, event  # noqa: E402
from sqlalchemy.exc import SQLAlchemyError  # noqa: E402
from sqlalchemy.orm import Session, sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app.core.rate_limit import rate_limiter  # noqa: E402
from app.database.mysql import Base, get_db  # noqa: E402
import app.models  # noqa: E402, F401
from app.main import app  # noqa: E402
from app.services.scan_service import get_ml_engine  # noqa: E402


class _FakeMLEngine:
    def predict(
        self, raw_url: str, top_k: int = 5, include_explanation: bool = True
    ) -> Dict[str, Any]:
        if not raw_url or not raw_url.strip():
            raise ValueError("URL input cannot be empty or whitespace-only.")
        if raw_url.strip() == "INVALID_TRIGGER":
            raise ValueError("Invalid URL input.")
        is_phish = "login" in raw_url.lower()
        return {
            "url": raw_url.strip(),
            "prediction": {
                "class_id": 3 if is_phish else 0,
                "class_name": "phishing" if is_phish else "benign",
                "confidence": 0.92 if is_phish else 0.96,
            },
            "probabilities": {
                "benign": 0.04 if is_phish else 0.96,
                "defacement": 0.02 if is_phish else 0.01,
                "malware": 0.02 if is_phish else 0.01,
                "phishing": 0.92 if is_phish else 0.02,
            },
            "risk": {
                "score": 96.0 if is_phish else 4.0,
                "level": "Critical" if is_phish else "Low",
                "method": "100 * (1 - P(benign))",
            },
            "explanation": {
                "method": "SHAP",
                "top_features": (
                    [
                        {
                            "feature": "suspicious_keyword_count",
                            "value": 1.0,
                            "shap_value": 0.25,
                            "abs_shap_value": 0.25,
                            "direction": "increases_probability",
                        }
                    ][:top_k]
                    if include_explanation
                    else []
                ),
            },
        }


class TestMySQLFastAPIBackend(unittest.TestCase):
    def setUp(self) -> None:
        self.test_engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )

        @event.listens_for(self.test_engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(bind=self.test_engine)
        self.TestingSessionLocal = sessionmaker(
            bind=self.test_engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
        self.fake_engine = _FakeMLEngine()
        rate_limiter.reset()

        def override_get_db() -> Generator[Session, None, None]:
            db = self.TestingSessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_ml_engine] = lambda: self.fake_engine

        self.init_patch = patch("app.main.init_database", new=AsyncMock(return_value=True))
        self.close_patch = patch("app.main.close_database", new=AsyncMock())
        self.ping_patch = patch("app.main.ping_database", new=AsyncMock(return_value=True))
        self.init_patch.start()
        self.close_patch.start()
        self.ping_patch.start()

        self.client = TestClient(app)
        self.client.__enter__()

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)
        self.init_patch.stop()
        self.close_patch.stop()
        self.ping_patch.stop()
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=self.test_engine)
        self.test_engine.dispose()

    def _register_and_get_headers(self, email: str, name: str = "Test User") -> Dict[str, str]:
        resp = self.client.post(
            "/api/auth/register",
            json={"name": name, "email": email, "password": "StrongPassword1"},
        )
        self.assertEqual(resp.status_code, 201, resp.text)
        token = resp.json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    def test_root_health_and_docs(self) -> None:
        r_root = self.client.get("/")
        self.assertEqual(r_root.status_code, 200)
        self.assertEqual(r_root.json()["status"], "running")

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["database"], "connected")

        self.assertEqual(self.client.get("/docs").status_code, 200)

    def test_register_duplicate_email_rejected(self) -> None:
        self._register_and_get_headers("alice@example.com", "Alice")
        r_dup = self.client.post(
            "/api/auth/register",
            json={"name": "Alice Two", "email": "alice@example.com", "password": "StrongPassword1"},
        )
        self.assertEqual(r_dup.status_code, 409)

    def test_login_success_and_failure(self) -> None:
        self._register_and_get_headers("bob@example.com", "Bob")

        r_ok = self.client.post(
            "/api/auth/login",
            json={"email": "bob@example.com", "password": "StrongPassword1"},
        )
        self.assertEqual(r_ok.status_code, 200)
        self.assertIn("access_token", r_ok.json())
        self.assertNotIn("password_hash", r_ok.json()["user"])

        r_bad = self.client.post(
            "/api/auth/login",
            json={"email": "bob@example.com", "password": "WrongPassword9"},
        )
        self.assertEqual(r_bad.status_code, 401)

    def test_protected_endpoints_require_token(self) -> None:
        self.assertEqual(self.client.get("/api/auth/me").status_code, 401)
        self.assertEqual(self.client.get("/api/scans").status_code, 401)
        self.assertEqual(
            self.client.post("/api/scans", json={"url": "https://example.com"}).status_code,
            401,
        )

    def test_auth_me_returns_safe_user(self) -> None:
        headers = self._register_and_get_headers("carol@example.com", "Carol")
        r = self.client.get("/api/auth/me", headers=headers)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["email"], "carol@example.com")
        self.assertNotIn("password_hash", r.json())

    def test_scan_url_and_history_lifecycle(self) -> None:
        headers = self._register_and_get_headers("dave@example.com", "Dave")

        r_scan = self.client.post(
            "/api/scans",
            json={"url": "http://paypal-login.example.com", "include_explanation": True},
            headers=headers,
        )
        self.assertEqual(r_scan.status_code, 201, r_scan.text)
        body = r_scan.json()
        scan_id = body["id"]
        self.assertEqual(body["predicted_class"], "phishing")
        self.assertEqual(body["risk_level"], "Critical")
        self.assertEqual(len(body["explanation"]["top_features"]), 1)

        r_fast = self.client.post(
            "/api/scans",
            json={"url": "https://example.com", "include_explanation": False},
            headers=headers,
        )
        self.assertEqual(r_fast.status_code, 201)
        self.assertEqual(r_fast.json()["explanation"]["top_features"], [])

        r_list = self.client.get("/api/scans?skip=0&limit=10", headers=headers)
        self.assertEqual(r_list.status_code, 200)
        self.assertEqual(r_list.json()["total"], 2)

        r_get = self.client.get(f"/api/scans/{scan_id}", headers=headers)
        self.assertEqual(r_get.status_code, 200)
        self.assertEqual(r_get.json()["id"], scan_id)

        r_del = self.client.delete(f"/api/scans/{scan_id}", headers=headers)
        self.assertEqual(r_del.status_code, 204)
        self.assertEqual(self.client.get(f"/api/scans/{scan_id}", headers=headers).status_code, 404)

    def test_invalid_url_and_scan_id_rejected(self) -> None:
        headers = self._register_and_get_headers("eve@example.com", "Eve")
        self.assertEqual(
            self.client.post("/api/scans", json={"url": "   "}, headers=headers).status_code,
            422,
        )
        self.assertEqual(
            self.client.post("/api/scans", json={"url": "INVALID_TRIGGER"}, headers=headers).status_code,
            400,
        )
        self.assertEqual(
            self.client.get("/api/scans/not-an-integer", headers=headers).status_code,
            400,
        )

    def test_cross_user_access_blocked(self) -> None:
        headers_a = self._register_and_get_headers("usera@example.com", "User A")
        headers_b = self._register_and_get_headers("userb@example.com", "User B")

        r_scan = self.client.post(
            "/api/scans",
            json={"url": "https://example.com"},
            headers=headers_a,
        )
        scan_id = r_scan.json()["id"]

        self.assertEqual(self.client.get(f"/api/scans/{scan_id}", headers=headers_b).status_code, 404)
        self.assertEqual(self.client.delete(f"/api/scans/{scan_id}", headers=headers_b).status_code, 404)
        self.assertEqual(self.client.get("/api/scans", headers=headers_b).json()["total"], 0)

    def test_database_failure_handled_gracefully(self) -> None:
        headers = self._register_and_get_headers("frank@example.com", "Frank")

        class _BrokenSession:
            def query(self, *_args, **_kwargs):
                raise SQLAlchemyError("Simulated DB outage")

            def close(self) -> None:
                pass

        app.dependency_overrides[get_db] = lambda: _BrokenSession()
        r = self.client.get("/api/scans", headers=headers)
        self.assertEqual(r.status_code, 503)


if __name__ == "__main__":
    unittest.main()
