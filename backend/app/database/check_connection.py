"""
Safe MySQL connectivity diagnostic utility.

Verifies local MySQL Server reachability using `app.core.config.settings`
without ever printing passwords, JWT secrets, or connection URIs.

Run from `backend/`:
    venv311/bin/python -m app.database.check_connection
"""

from __future__ import annotations

import sys
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings  # noqa: E402
from app.database.mysql import _build_engine  # noqa: E402


def run_diagnostic() -> int:
    print("MySQL Connectivity Diagnostic")
    print("-" * 40)
    print(f"Host     : {settings.mysql_host}:{settings.mysql_port}")
    print(f"Database : {settings.mysql_database}")
    print(f"User set : {'yes' if bool(settings.mysql_user) else 'no (missing)'}")
    print(f"Pass set : {'yes' if bool(settings.mysql_password) else 'no (empty)'}")

    if not settings.mysql_user:
        print("Status   : BLOCKED - MYSQL_USER is not configured in backend/.env.")
        return 2

    engine = _build_engine()
    try:
        with engine.connect() as conn:
            row = conn.execute(text("SELECT DATABASE(), VERSION()")).fetchone()
            tables = [r[0] for r in conn.execute(text("SHOW TABLES")).fetchall()]
        print(f"Status   : CONNECTED (db={row[0]}, version={row[1]})")
        print(f"Tables   : {tables}")
        return 0
    except SQLAlchemyError as exc:
        print(f"Status   : FAILED ({type(exc).__name__})")
        print("Detail   : Could not authenticate or connect to MySQL Server.")
        return 1
    finally:
        engine.dispose()


if __name__ == "__main__":
    sys.exit(run_diagnostic())
