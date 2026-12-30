# Changelog

All notable changes to OpenAutoML will be documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Milestone 2A (`AML-020`) — Shared Database & Dataset Foundation
- **Added** SQLAlchemy 2.x `DatabaseManager` with SQLite WAL/foreign-key/busy-timeout PRAGMAs, session/transaction scoping, and Alembic migration setup (`backend/app/core/database.py`, `backend/app/core/migrations.py`, `backend/alembic/`).
- **Added** `Dataset` metadata ORM model (`backend/app/models/dataset.py`) with UUID primary keys, `UTCDateTime`, constraints, indexes, and initial migration `0001_create_datasets_table`.
- **Added** `DatasetRepository` protocol and `SQLAlchemyDatasetRepository` (`backend/app/repositories/dataset_repository.py`) with bounded pagination and service-owned transactions.
- **Hardened** `LocalStorageService` (`backend/app/core/storage.py`) with `StorageService` protocol, streaming SHA-256 uploads, symlink refusal (`O_NOFOLLOW`), exclusive no-overwrite creation (`O_EXCL`), per-file and total storage quotas, permission/`ENOSPC` handling, and temporary file cleanup.
- **Added** shared dataset Pydantic v2 contracts (`backend/app/schemas/common.py`, `backend/app/schemas/dataset.py`) and strict JSON preview serialization for dates, decimals, bytes, and custom objects.
- **Added** shared integration boundaries (`backend/app/services/exceptions.py`, `backend/app/services/dataset_access.py`, `backend/app/api/dependencies.py`, `backend/app/api/router.py`, independent routers `dataset_management.py` and `dataset_inspection.py`) and parallel task specs (`AML-021`, `AML-022`).

### Workflow & Governance
- **Changed** AI-agent and team workflow policies (`AGENTS.md`, `CONTRIBUTING.md`, `docs/development/team-workflow.md`, `docs/development/definition-of-done.md`) to enforce mandatory step-based Conventional Commits on development branches with automatic local commit authorization and per-step commit reporting.

### Milestone 1.1 — Foundation Hardening & Collaborative Setup
- **Added** root `AGENTS.md`, `backend/AGENTS.md`, and `frontend/AGENTS.md` AI-agent governance manuals.
- **Added** GitHub issue templates (development task, feature request, bug report), pull request template, and GitHub Actions CI workflow (`.github/workflows/ci.yml`).
- **Added** environment-driven backend `Settings` (`backend/app/core/config.py`), `.env.example`, and structured logging (`backend/app/core/logging.py`).
- **Added** `LocalStorageService` (`backend/app/core/storage.py`) with UUID storage keys, display filename sanitization, and path-traversal containment.
- **Hardened** dataset loading (`backend/app/ml_engine/dataset_loader.py`) with XLSX ZIP-slip/zip-bomb checks, CSV NUL-byte detection, row/column limits, duplicate/blank header normalization, and strict JSON float handling.
- **Fixed** potential duplicate-column crash and non-finite (`inf`/`-inf`) JSON serialization issues in `dataset_analyzer.py`.
- **Hardened** FastAPI CORS defaults and added generic HTTP 500 error redaction in `backend/app/main.py`.
- **Improved** frontend API client (`frontend/src/services/api.js`) with `AbortController` timeouts/cancellation and added accessibility attributes to `StatusBadge`.
- **Added** Ruff (`backend/pyproject.toml`), ESLint (`frontend/eslint.config.js`), `backend/requirements-dev.txt`, and 21 new config/storage/security regression tests.
- **Added** structured documentation under `docs/` (architecture, security threat model, development workflow, project roadmap/status, and ADRs), plus `CONTRIBUTING.md`, `SECURITY.md`, and `CODE_OF_CONDUCT.md`.

## [0.1.0-foundation] — Milestone 1
- **Added** initial FastAPI application (`GET /`, `GET /api/health`).
- **Added** initial CSV/XLSX dataset loader and basic dataset analyzer.
- **Added** initial React + Vite frontend scaffold with backend health display.
- **Added** initial 16 backend unit and health tests.
- **Added** `.gitignore`, `LICENSE` (MIT), local `storage/` layout, and initial `README.md`.
