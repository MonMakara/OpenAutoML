# System Architecture

OpenAutoML uses a **modular monolith** architecture: one backend service and one single-page React frontend with explicit internal module boundaries. This keeps local setup simple for beginners and small teams while preserving clean seams for future scaling.

---

## High-Level Layers

```text
Browser (React + Vite)
   │  HTTP/JSON via frontend/src/services/api.js
   ▼
FastAPI API Layer (backend/app/api/)
   │  Validation via backend/app/schemas/
   ▼
Application Services (backend/app/services/)  [Planned: Milestone 2+]
   ├──► Database Layer (SQLAlchemy / SQLite)  [Planned: Milestone 2+]
   ├──► Storage Gateway (backend/app/core/storage.py)  [Implemented]
   └──► ML Engine (backend/app/ml_engine/)    [Partially Implemented]
```

---

## Implemented vs. Planned Components

| Layer / Module | Path | Status | Responsibility |
| --- | --- | --- | --- |
| Frontend UI | `frontend/src/` | **Implemented (basic)** | Dashboard + backend health status check. |
| Frontend API Client | `frontend/src/services/api.js` | **Implemented** | Centralized `fetch`, timeout, abort handling, error parsing. |
| FastAPI Entry & Middleware | `backend/app/main.py` | **Implemented** | App factory, CORS, lifespan storage init, global 500 handler. |
| Health API | `backend/app/api/health.py` | **Implemented** | `GET /api/health`. |
| Configuration | `backend/app/core/config.py` | **Implemented** | Environment-driven immutable `Settings`. |
| Structured Logging | `backend/app/core/logging.py` | **Implemented** | Consistent log format without user data leakage. |
| Storage Gateway | `backend/app/core/storage.py` | **Implemented** | Containment-enforced local file storage using UUID keys. |
| Dataset Loader & Analyzer | `backend/app/ml_engine/` | **Implemented** | Validated CSV/XLSX loading, preview, and EDA stats. |
| Dataset Schemas | `backend/app/schemas/dataset.py` | **Implemented** | Pydantic v2 contracts for preview & analysis. |
| SQLite / SQLAlchemy DB | `backend/app/core/database.py`, `models/` | **Planned (M2)** | Persist dataset, experiment, training job, and model metadata. |
| Dataset Upload & Services | `backend/app/api/datasets.py`, `services/` | **Planned (M2)** | Upload, list, preview, analyze, and delete datasets. |
| ML Preprocessing & Training | `backend/app/ml_engine/` | **Planned (M3–M4)** | Pipelines, training, evaluation, comparison, export, prediction. |
| Background Training Jobs | `backend/app/services/` | **Planned (M3–M4)** | Non-blocking training execution with status/cancellation. |

---

## Non-Negotiable Architectural Rules

1. **API routes stay thin:** `app/api/` validates HTTP input/output and delegates business logic to `app/services/`.
2. **ML engine is web-agnostic:** `app/ml_engine/` must never import `fastapi` or `starlette`.
3. **Storage goes through the gateway:** Never construct file paths directly from user-provided filenames; use `LocalStorageService`.
4. **Database stays isolated:** ORM models and queries will live behind repository/service boundaries, not inside route handlers or `ml_engine`.
5. **Frontend centralizes network calls:** Components never call raw `fetch()` directly.

---

## Incremental Scalability Path (Deferred Until Needed)

| Concern | Current / Near-Term | Future Evolution | Boundary Enabling Migration |
| --- | --- | --- | --- |
| Database | SQLite (Milestone 2) | PostgreSQL | SQLAlchemy ORM + Alembic migrations |
| File Storage | Local disk (`storage/`) | S3 / MinIO object storage | `LocalStorageService` interface (`storage.py`) |
| Training Execution | In-process worker / threadpool | External worker queue (e.g., Dramatiq/Celery) | Job repository + status/progress API contract |
| Deployment | Local `uvicorn` + `vite` | Docker Compose (v1.0) | Environment-driven `Settings` (`config.py`) |
| Access Control | Local single-user | Authenticated multi-user | User ownership columns + auth middleware |
