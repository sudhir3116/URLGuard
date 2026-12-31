# Alembic Migrations Directory

This directory is reserved for **Alembic** schema migrations targeting the local
MySQL database (`malicious_url_detection`) once SQLAlchemy ORM models (`User`
and `Scan`) are implemented.

## Planned Setup (Next Task)

```bash
cd backend
source venv311/bin/activate
pip install sqlalchemy pymysql alembic
alembic init migrations
```

After configuring `sqlalchemy.url` to read from `backend/.env` (never hardcode
credentials in `alembic.ini`), generate and apply migrations with:

```bash
alembic revision --autogenerate -m "initial schema"
alembic upgrade head
```

> **Safety note:** Do **not** drop or recreate the existing `malicious_url_detection` database.
