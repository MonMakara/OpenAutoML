# System Architecture

OpenAutoML uses a **modular monolith** architecture: one backend service and one single-page React frontend with explicit internal module boundaries. This keeps local setup simple for beginners and small teams while preserving clean seams for future scaling and parallel two-developer workflows.

---

## High-Level Layers

```text
Browser (React + Vite)
   │  Shared HTTP client: frontend/src/services/api.js
   │  Feature clients:    datasetManagementApi.js (AML-021) | datasetInspectionApi.js (AML-022)
   ▼
FastAPI API Layer (backend/app/api/)
   │  router.py mounts independent routers:
   │    - health.py
   │    - dataset_management.py (AML-021)
   │    - dataset_inspection.py (AML-022)
   │  Shared DI: backend/app/api/dependencies.py
   │  Contracts: backend/app/schemas/ (common.py, dataset.py)
   ▼
Application Services (backend/app/services/)
   │  Shared read/validation boundary: dataset_access.py, exceptions.py
   ├──► Repositories (backend/app/repositories/) -> SQLAlchemy + Alembic (core/database.py, models/)
   ├──► Storage Gateway (backend/app/core/storage.py) -> Local filesystem (storage/)
   └──► ML Engine (backend/app/ml_engine/) -> Web- & DB-agnostic pandas/scikit-learn modules
```

---

## Implemented vs. Planned Components

| Layer / Module | Path | Status | Responsibility |
| --- | --- | --- | --- |
| Frontend UI & Clients | `frontend/src/` | **Implemented (M2)** | Dashboard health, dataset upload/list/rename/download/delete (`features/dataset-management/`), and dataset detail workspace (`#/datasets/<id>` in `features/dataset-inspection/`). |
| FastAPI App & Router Registry | `backend/app/main.py`, `api/router.py`, `api/dependencies.py` | **Implemented** | App factory, CORS, lifespan, `ServiceError` + 500 handlers, request DI, router mounting. |
| Health API | `backend/app/api/health.py` | **Implemented** | `GET /api/health`. |
| Dataset Management API & Service | `api/dataset_management.py`, `services/dataset_management_service.py` | **Implemented (AML-021)** | Upload, list, get, rename, original download, safe delete. |
| Dataset Inspection API & Service | `api/dataset_inspection.py`, `services/dataset_inspection_service.py` | **Implemented (AML-022)** | Paginated preview, basic profiling, bounded in-process `AnalysisCache`. |
| Configuration & Logging | `core/config.py`, `core/logging.py` | **Implemented** | Environment-driven immutable `Settings` + structured logging. |
| Database & Migrations | `core/database.py`, `core/migrations.py`, `alembic/` | **Implemented (AML-020)** | SQLAlchemy 2.x engine/sessions, SQLite WAL/FK PRAGMAs, Alembic migrations. |
| Dataset ORM & Repository | `models/dataset.py`, `repositories/dataset_repository.py` | **Implemented (AML-020)** | `datasets` metadata table + `DatasetRepository` with bounded pagination. |
| Storage Gateway | `core/storage.py` | **Implemented (AML-020)** | `StorageService` protocol & `LocalStorageService` (UUID keys, streaming SHA-256, symlink/quota/overwrite guards). |
| Shared Dataset Contracts & Access | `schemas/common.py`, `schemas/dataset.py`, `services/dataset_access.py`, `services/exceptions.py` | **Implemented (AML-020–022)** | Shared Pydantic schemas, domain exceptions, and DB+storage+loader access boundary. |
| Dataset Loader & Analyzer | `backend/app/ml_engine/` | **Implemented (M1–M2)** | Hardened CSV/XLSX loading, strict JSON preview, semantic type inference, and EDA profiling. |
| ML Preprocessing, Training & Inference | `ml_engine/`, `services/` | **Planned (M3–M5)** | Pipelines, bounded background training, evaluation, comparison, export, prediction. |

---

## Frontend Feature Boundaries (Parallel Milestone 2)

To prevent frontend merge conflicts during Milestone 2:
- **Shared transport (keep stable):** `frontend/src/services/api.js` (`apiRequest`, `fetchHealth`).
- **AML-021 feature files:** `frontend/src/services/datasetManagementApi.js` and `frontend/src/features/dataset-management/` (upload form, dataset list, rename/delete/download actions).
- **AML-022 feature files:** `frontend/src/services/datasetInspectionApi.js` and `frontend/src/features/dataset-inspection/` (preview table, column type badges, missing/duplicate/stats summary views).
- **Navigation integration:** Keep `frontend/src/App.jsx` minimal; coordinate any shared top-level navigation tabs when integrating AML-021 and AML-022.

---

## Non-Negotiable Architectural Rules

1. **API routes stay thin:** `app/api/` validates HTTP input/output and delegates business logic to `app/services/`.
2. **Database queries stay in repositories:** Never put SQLAlchemy queries inside `app/api/` or `app/ml_engine/`.
3. **Services own transactions:** Repositories flush; application services commit/rollback.
4. **ML engine stays independent:** `app/ml_engine/` must never import `fastapi`, `starlette`, or `sqlalchemy`.
5. **Storage goes through `StorageService`:** Never build paths from user filenames or return absolute OS paths in API responses.
6. **Frontend centralizes network calls:** Components call backend APIs exclusively through `frontend/src/services/`.
