# ADR-003: Storage and Database Boundaries

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

OpenAutoML needs zero-configuration local persistence for metadata (datasets, experiments, models) and binary artifacts (uploaded CSV/XLSX files, trained scikit-learn pipelines, reports), while keeping a clean upgrade path to PostgreSQL and cloud object storage if multi-user hosting is needed later.

## Decision

- **File storage:** Introduce `LocalStorageService` (`backend/app/core/storage.py`) immediately in Milestone 1.1. All file writes/reads/deletes must go through this gateway using random UUID4 storage keys and canonical path containment (`is_relative_to`). User-supplied filenames are sanitized for display metadata only.
- **Database:** Use **SQLite via SQLAlchemy 2.x** starting in Milestone 2, keeping database sessions and ORM models isolated from `ml_engine/` and HTTP routes, and avoiding SQLite-only raw SQL.

## Alternatives Considered

1. **PostgreSQL + MinIO/S3 from day one:** Rejected—violates local-first simplicity and adds Docker/service prerequisites before core features exist.
2. **Direct filesystem paths using uploaded filenames:** Rejected—creates path-traversal and filename-collision security vulnerabilities.

## Consequences

- **Positive:** Eliminates path-traversal risks upfront, preserves simple local setup, and allows swapping `LocalStorageService` or the SQLAlchemy connection string later without rewriting business or ML logic.
- **Negative:** Slightly more boilerplate than direct `open()` calls, which is well worth the security and portability benefits.
