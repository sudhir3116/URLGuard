# Alembic Migrations Directory

This directory contains **Alembic** schema migrations targeting the local MySQL
database (`malicious_url_detection`) for the `User` and `Scan` SQLAlchemy ORM
models (`backend/migrations/versions/0001_initial_schema.py`).

## Apply Migrations

```bash
cd backend
source venv311/bin/activate
alembic upgrade head
```

## Create a New Migration

```bash
alembic revision --autogenerate -m "describe_change"
alembic upgrade head
```

> **Safety note:** Do **not** drop or recreate the existing `malicious_url_detection` database.
