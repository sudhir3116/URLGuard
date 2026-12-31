# Phase 8 Live Environment Verification Report (Historical — MongoDB/Motor Era)

> **Historical Note:** This report records the original **2026-12-30** Phase 8 live verification conducted against the earlier **FastAPI + Motor/MongoDB** implementation. The current backend architecture has since migrated to **FastAPI + MySQL + SQLAlchemy + Alembic** (see `README.md` and `backend/README.md`). Historical test outputs below are preserved verbatim for audit traceability.

- **Date:** 2026-12-30
- **Target (Historical):** `Malicious_URL_Detection/backend` (FastAPI + Motor/MongoDB + Random Forest + SHAP)
- **Overall Status:** **VERIFIED — READY FOR PHASE 9 (React Frontend Integration)**

---

## 1. Environment Verification
| Check | Status | Details |
|---|---|---|
| Python virtual environment (`backend/venv`) | **PASS** | Python 3.9, all imports succeeded (`ALL_IMPORTS_OK`) |
| Backend dependencies installed | **PASS** | `fastapi`, `motor`, `pymongo`, `bcrypt`, `PyJWT`, `python-dotenv`, `email-validator`, `shap`, `scikit-learn`, `pandas`, `numpy` |
| `backend/.env` created | **PASS** | Created locally (excluded from Git via `.gitignore`) |
| `JWT_SECRET_KEY` configured | **PASS** | Cryptographically random 43-char secret generated via `secrets.token_urlsafe(32)` (value not printed or logged) |
| Development database target | **PASS** | `mongodb://localhost:27017` → database `malicious_url_detection` |
| Sensitive files excluded from Git | **PASS** | `.gitignore` excludes `.env`, `*.env`, `venv/`, and large model/raw files |

---

## 2. MongoDB Connection & Index Status (LIVE)
- `mongosh --quiet --eval "db.runCommand({ping:1})"` → **`{ ok: 1 }`** (running locally)
- FastAPI lifespan connected cleanly to `malicious_url_detection`
- Verified indexes created in live MongoDB:
  - `users`: `_id_`, `uq_users_email` (unique)
  - `scans`: `_id_`, `idx_scans_user_created_at` (compound `user_id ASC`, `created_at DESC`)

---

## 3. API Endpoint Results (LIVE via FastAPI `TestClient` + Real MongoDB + Real ML)
> **Note on test types:** Previous `tests/test_api.py` (10/10 passed) used isolated **in-memory fake DB + mocked ML**. The checks below ran against **live local MongoDB** and the **real Phase 5 Random Forest + Phase 6 SHAP engine**. All temporary QA users and scans were deleted cleanly afterward.

| Endpoint | Expected | Actual | Status |
|---|---|---|---|
| `GET /` | `200` | `200` | **PASS** |
| `GET /health` | `200`, `mongodb: connected` | `200`, `{"status": "healthy", "mongodb": "connected"}` | **PASS** |
| `GET /docs` | `200` (Swagger UI) | `200` | **PASS** |
| `POST /api/auth/register` (User A & B) | `201`, no `password_hash` | `201`, no `password_hash` | **PASS** |
| `POST /api/auth/register` (duplicate email) | `409` | `409` | **PASS** |
| `POST /api/auth/login` (valid) | `200`, returns JWT | `200`, returns JWT | **PASS** |
| `POST /api/auth/login` (wrong password) | `401` | `401` | **PASS** |
| `GET /api/auth/me` (valid JWT) | `200`, no `password_hash` | `200`, no `password_hash` | **PASS** |
| `GET /api/auth/me` (missing JWT) | `401` | `401` | **PASS** |
| `GET /api/scans` (invalid JWT) | `401` | `401` | **PASS** |
| `POST /api/scans` (real ML + SHAP) | `201` | `201` | **PASS** |
| `GET /api/scans` (history) | `200`, `total: 1` | `200`, `total: 1` | **PASS** |
| `GET /api/scans/{scan_id}` (owner) | `200` | `200` | **PASS** |
| `GET /api/scans/{scan_id}` (other user) | `404` | `404` | **PASS** |
| `DELETE /api/scans/{scan_id}` (other user) | `404` | `404` | **PASS** |
| `DELETE /api/scans/{scan_id}` (owner) | `204` | `204` | **PASS** |
| `GET /api/scans/{scan_id}` (after delete) | `404` | `404` | **PASS** |

---

## 4. Real URL Scan Result (LIVE ML + SHAP)
- **URL tested (harmless):** `https://www.wikipedia.org/wiki/Machine_learning`
- **Predicted class:** `benign` (`confidence = 0.787002`)
- **Probabilities** (`sum = 1.000001`):
  - `benign`: `0.787002`
  - `defacement`: `0.002041`
  - `malware`: `0.000512`
  - `phishing`: `0.210446`
- **Risk assessment:** `score = 21.3` (**Moderate**)
- **Matches direct `URLPredictionEngine.predict()` output:** **`true`**
- **Top 5 SHAP features returned:**
  1. `dot_count` (`1.0`, `+0.097661`)
  2. `tld_length` (`3.0`, `+0.074446`)
  3. `special_char_count` (`1.0`, `+0.059205`)
  4. `path_length` (`22.0`, `+0.044257`)
  5. `slash_count` (`2.0`, `+0.041449`)

> **Research observation:** The elevated `P(phishing)=0.2104` on Wikipedia reflects the noisy `en.wikipedia.org` phishing labels identified during the Phase 2 bias audit (`536` rows) — consistent with why the risk index is documented as model-derived rather than calibrated ground-truth risk.

---

## 5. Security Verification
- Password stored in live MongoDB hashed with **bcrypt** (`$2b$` prefix): **PASS**
- `password_hash` absent from all API responses: **PASS**
- Missing / invalid JWT rejected with `401`: **PASS**
- Cross-user scan read/delete blocked (`404`): **PASS**
- Rate limiting enforced on `/api/auth/login` (`20/min`, triggered **`429`** twice on 22 requests): **PASS**
- Reserved `.test` email TLD rejected by `email-validator` (`422`): **PASS**
- Safe global exception handler prevents stack trace leakage: **PASS**

---

## 6. ML Integrity Verification
- Expected SHA-256: `fdf169784a7b69afea4697df08278f2432d6576cd5bb33be616d5dff18cbb452`
- Before verification: **MATCH**
- After verification: **MATCH**
- Model unchanged: **`true`**
- No retraining or modification of Phase 5–7 artifacts occurred.

---

## 7. Issues Found & Resolved
1. **`backend/.env` was not yet created** — generated locally with a cryptographically strong 43-character `JWT_SECRET_KEY` (excluded from Git).
2. **Initial verification script used `.test` TLD** — `email-validator` correctly rejected RFC reserved `.test` domains (`422`). Re-ran verification using `@example.com` addresses; all checks passed.

---

## 8. Final Readiness
**Phase 8 is fully verified** against live local MongoDB and the real Random Forest + SHAP prediction engine. The project is **ready for Phase 9: React.js Frontend Integration**.
