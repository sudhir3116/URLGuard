# URLGuard ML — FastAPI Backend

REST API integrating the Phase 5 Random Forest classifier (24 scheme-agnostic lexical features), Phase 6 SHAP `TreeExplainer`, Phase 7 risk-scoring indicator, Phase 9 isotonic probability calibration & `Uncertain` abstention, URL X-ray component attribution, JWT authentication, and MySQL persistence via SQLAlchemy + Alembic.

---

## 1. Setup

```bash
cd backend
python3 -m venv venv311
source venv311/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Generate a secure `JWT_SECRET_KEY` and configure `MYSQL_USER`, `MYSQL_PASSWORD`, and `MYSQL_DATABASE` inside `backend/.env`:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

## 2. Database Migrations & Connectivity

Ensure your local MySQL database `malicious_url_detection` exists, then run Alembic migrations:

```bash
cd backend
source venv311/bin/activate
alembic upgrade head
python -m app.database.check_connection
```

Schema reference SQL is stored at `database/schema.sql`, and local backups belong in `database/backups/` (gitignored).

## 3. Run the API

```bash
cd backend
source venv311/bin/activate
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- API status: `http://127.0.0.1:8000/`
- Health check: `http://127.0.0.1:8000/health`
- Swagger UI docs: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## 4. Endpoints

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| `GET` | `/` | No | API status |
| `GET` | `/health` | No | Service & MySQL health check |
| `POST` | `/api/auth/register` | No | Register user & issue JWT |
| `POST` | `/api/auth/login` | No | Login & issue JWT |
| `GET` | `/api/auth/me` | Bearer JWT | Get current user profile |
| `POST` | `/api/scans` | Bearer JWT | Analyze URL (calibrated verdict, `Uncertain` gate, SHAP, URL X-ray) & persist to MySQL |
| `GET` | `/api/scans` | Bearer JWT | Paginated scan history for authenticated user |
| `GET` | `/api/scans/{scan_id}` | Bearer JWT | Retrieve single scan owned by user |
| `DELETE` | `/api/scans/{scan_id}` | Bearer JWT | Delete single scan owned by user |

## 5. Security Notes

- Passwords hashed with `bcrypt` (per-user salt); `password_hash` is never returned.
- JWT access tokens signed using `JWT_SECRET_KEY` from `backend/.env` with `iat` and `exp`.
- Per-IP rate limiting enabled on `/api/auth/*` and `/api/scans` (returns `429` + `Retry-After`).
- Strict per-user isolation: users can only read or delete their own scan records.
- The ML engine performs **offline lexical analysis only** — it never visits submitted URLs.
- If trained `.joblib` artifacts are missing on a fresh clone, `/api/scans` returns `503 Service Unavailable` with reproduction instructions.

## 6. Run Tests

Run the full backend test suite (44 tests across API, features, SHAP, prediction engine, calibration/uncertainty, and URL X-ray):

```bash
cd backend
python -m unittest discover -s tests -v
```
