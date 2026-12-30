# Verified Milestone Status

This document records **only verified implementation state**—never planned features.

---

## Milestone 1 — Project Foundation (Verified)

- FastAPI application (`GET /`, `GET /api/health`) — **Verified**
- CSV & XLSX dataset loader + preview helper — **Verified**
- Basic dataset analyzer (types, missing values, duplicates, descriptive stats) — **Verified**
- Initial React + Vite frontend scaffold displaying backend health — **Verified** (`vite build` succeeds)

## Milestone 1.1 — Foundation Hardening & Collaborative Setup (Verified Locally)

- Environment-driven `Settings`, `.env.example`, production debug guard, structured logging, generic 500 handler — **Verified**
- Hardened CSV/XLSX validation (NUL-byte check, XLSX zip-slip/zip-bomb checks, row/column limits, duplicate/blank column normalization, strict JSON float handling) — **Verified**
- AI-agent governance (`AGENTS.md`, `backend/AGENTS.md`, `frontend/AGENTS.md`), step-based commit policy, GitHub templates & CI workflow — **Verified locally**
- Quality gates: Ruff, ESLint, pytest, Vite build, `pip-audit`, `npm audit` — **Verified locally**

## Milestone 2A (`AML-020`) — Shared Database & Dataset Foundation (Verified Locally)

- SQLAlchemy 2.x `DatabaseManager` with SQLite WAL/FK/busy_timeout PRAGMAs, session/transaction scoping, and Alembic migration setup (`backend/alembic/`, `core/database.py`, `core/migrations.py`) — **Verified**
- `Dataset` metadata ORM model (`models/dataset.py`) with UUID primary keys, UTC timestamps (`UTCDateTime`), constraints, indexes, and Alembic migration `0001_create_datasets_table` — **Verified**
- `DatasetRepository` protocol & `SQLAlchemyDatasetRepository` (`repositories/dataset_repository.py`) with bounded pagination and service-owned transactions — **Verified**
- Hardened `StorageService` protocol & `LocalStorageService` (`core/storage.py`) with streaming SHA-256 writes, symlink refusal (`O_NOFOLLOW`), no-overwrite exclusive creation (`O_EXCL`), per-file and total quota enforcement, permission/`ENOSPC` handling, and temporary file cleanup — **Verified**
- Shared dataset API Pydantic contracts (`schemas/common.py`, `schemas/dataset.py`) and strict JSON preview serialization for dates, decimals, bytes, and custom objects — **Verified**
- Shared integration boundaries (`services/exceptions.py`, `services/dataset_access.py`, `api/dependencies.py`, `api/router.py`, independent router entry points `api/dataset_management.py` and `api/dataset_inspection.py`) — **Verified**
- Backend test suite: **65 passing tests** (`pytest -v`), Ruff lint/format clean, `pip check` clean, frontend lint/build clean.

## Next Tasks (Ready for Parallel Development — Not Yet Implemented)

- **AML-021:** Dataset Upload & Lifecycle Management (backend routes/service + frontend upload/list UI)
- **AML-022:** Dataset Preview & Analysis (backend preview/analysis routes/service + frontend inspection UI)
- See [docs/project/milestone-2-parallel-tasks.md](milestone-2-parallel-tasks.md).

## Future Milestones (Not Yet Implemented)

- Remote GitHub push & branch protection rules (requires human action)
- Preprocessing pipelines, ML training, evaluation, comparison, model download, and predictions (Milestones 3–5)
- Docker packaging (Milestone 6)
