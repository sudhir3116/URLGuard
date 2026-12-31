# URLGuard ML — Malicious URL Detection Using Machine Learning

Four-class malicious URL detection platform (`benign`, `defacement`, `malware`, `phishing`) featuring a scheme-agnostic Random Forest classifier (24 lexical/structural features), isotonic probability calibration with an **`Uncertain`** abstention verdict, **URL X-ray** component-level SHAP explainability, a FastAPI + MySQL backend with JWT authentication, and a React + Vite threat intelligence frontend.

> **Offline Lexical Analysis Only:** URLGuard ML never visits, resolves, or sends HTTP/DNS requests to submitted URLs.

---

## Key Features

- **Four-Class + Uncertain Classification:** Predicts `benign`, `defacement`, `malware`, or `phishing` using 24 scheme-agnostic lexical/structural features (`backend/ml/features.py`).
- **Probability Calibration & Abstention:** Uses `CalibratedClassifierCV` (isotonic regression fit on a hostname-grouped validation split) and returns `verdict: "Uncertain"` (`abstained: true`) when calibrated confidence falls below the configured threshold (default `0.75`). *Uncertain means the model lacks sufficient confidence—not that the URL is safe.*
- **URL X-ray & SHAP Explainability:** Decomposes submitted URLs into structural components (`scheme`, `userinfo`, `subdomain`, `domain`, `port`, `path`, `query`, `fragment`) and maps justified SHAP `TreeExplainer` contributions to each component while keeping whole-URL features (`url_length`, `url_entropy`, etc.) separate in `global_features`.
- **Model-Derived Risk Indicator:** Computes `100 * (1 - P(benign))` (`Low`, `Moderate`, `High`, `Critical`). Documented as a lexical risk indicator rather than a real-world probability of attack or actual harm.
- **Full-Stack Security & Persistence:** JWT authentication (`bcrypt` + `PyJWT`), per-IP rate limiting, strict per-user MySQL scan history isolation (`SQLAlchemy` + `Alembic`), and a five-module React UI (`Command`, `URL Analysis`, `Threat Analytics`, `Scan History`, `Reliability`).

---

## Tech Stack

- **Frontend:** React 18, Vite 6, React Router, Axios, Framer Motion, Recharts, Lucide React
- **Backend:** FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.x, Alembic, PyMySQL, PyJWT, bcrypt
- **ML & Explainability:** Python 3.11+, Scikit-learn 1.6.1, SHAP 0.49.1, Pandas, NumPy, Joblib
- **Database:** MySQL 8+

---

## Project Structure

```text
Malicious_URL_Detection/
├── frontend/                  # React + Vite threat intelligence UI
│   ├── src/
│   │   ├── api/               # Centralized Axios client, auth & scan APIs
│   │   ├── components/        # AppShell, ProtectedRoute, RiskGauge, ThreatNetworkCanvas, UrlXray
│   │   ├── context/           # AuthContext, ScanContext
│   │   ├── data/              # Verified Phase 9 reliability metrics
│   │   └── pages/             # Login, Register, Dashboard, UrlAnalysis, ThreatAnalytics, ScanHistory, Reliability
│   └── .env.example
├── backend/
│   ├── app/
│   │   ├── core/              # Settings (.env), bcrypt/JWT security, rate limiting
│   │   ├── database/          # SQLAlchemy MySQL engine & session dependency
│   │   ├── dependencies/      # JWT get_current_user dependency
│   │   ├── models/            # User & Scan ORM models + serializers
│   │   ├── routers/           # /api/auth & /api/scans endpoints
│   │   ├── schemas/           # Pydantic request/response schemas
│   │   ├── services/          # ML prediction & MySQL orchestration
│   │   └── main.py            # FastAPI entrypoint
│   ├── ml/                    # Preprocessing, benchmark split, feature extraction, training, SHAP, calibration, URL X-ray
│   ├── migrations/            # Alembic schema migrations
│   ├── tests/                 # Unit & API integration tests (unittest)
│   ├── requirements.txt
│   ├── .env.example
│   └── README.md
├── database/
│   ├── schema.sql             # MySQL schema reference (malicious_url_detection)
│   └── backups/               # Local SQL dump backups (gitignored)
├── LICENSE
└── README.md
```

---

## Setup Instructions (Fresh Clone)

### 1. Database Setup (MySQL)

Create the MySQL database (if not already present):

```sql
CREATE DATABASE IF NOT EXISTS malicious_url_detection
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;
```

### 2. Backend Setup (FastAPI)

```bash
cd backend
python3 -m venv venv311
source venv311/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Generate a strong JWT secret and update `MYSQL_USER`, `MYSQL_PASSWORD`, and `JWT_SECRET_KEY` in `backend/.env`:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Apply database migrations and verify connectivity:

```bash
alembic upgrade head
python -m app.database.check_connection
```

Start the FastAPI server:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Frontend Setup (React + Vite)

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## Dataset & Model Reproduction (Excluded from Git)

Trained `.joblib` models (`backend/models/`) and datasets (`backend/dataset/`) are excluded from Git because several exceed GitHub's 100 MB file size limit. If `backend/models/phase5/random_forest_canonical.joblib` is missing, `/api/scans` returns `503 Service Unavailable` with instructions to generate the artifacts.

To reproduce the ML pipeline locally from `backend/`:

1. Place the raw 4-class URL dataset CSV (`url`, `type` columns) at `backend/dataset/raw/malicious_urls.csv`.
2. For external cross-dataset evaluation, download the UCI **PhiUSIIL Phishing URL Dataset** (UCI ID 967, CC BY 4.0) to `backend/dataset/external/phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv`.
3. Run the scripts in dependency order:

```bash
cd backend
source venv311/bin/activate
python ml/preprocess.py
python ml/prepare_benchmark.py
python ml/build_features.py
python ml/train_models.py
python ml/explainability.py
python ml/investigate_example_fp.py
python ml/reliability_validation.py
```

---

## Running Tests & Production Build

Backend unit and API tests (44 tests using an isolated in-memory SQLite test DB for API routes):

```bash
cd backend
python -m unittest discover -s tests -v
```

Frontend production build:

```bash
cd frontend
npm run build
```

---

## License

Application source code in this repository is licensed under the [MIT License](LICENSE). External datasets (such as the UCI PhiUSIIL Phishing URL Dataset, CC BY 4.0) retain their original licenses and terms of use.
