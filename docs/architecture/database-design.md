# Database Design

> **Status:** **Planned (Milestone 2+)** — No database tables or migrations are implemented in Milestone 1.1. This document defines the planned boundary so Milestone 2 starts cleanly.

---

## Strategy

- **Initial database:** SQLite via SQLAlchemy 2.x (zero external service required for local developers).
- **Future migration path:** PostgreSQL when multi-user concurrency or cloud deployment requires it. Keep SQLAlchemy models standard SQL-compatible (avoid SQLite-only raw SQL) and introduce Alembic once the initial schema lands.
- **Separation rule:** Database session management (`backend/app/core/database.py`) and ORM models (`backend/app/models/`) must remain separated from `ml_engine/` and HTTP route handlers.

---

## Planned Core Entities

1. **`datasets`** (Milestone 2)
   - `id` (UUID primary key)
   - `display_name` (sanitized original filename)
   - `storage_key` (UUID filename on disk; never user-controlled)
   - `file_format` (`csv` or `xlsx`)
   - `file_size_bytes`
   - `row_count`, `column_count`
   - `created_at`
2. **`experiments`** (Milestone 3)
   - `id` (UUID primary key)
   - `dataset_id` (FK -> `datasets.id`)
   - `target_column`, `problem_type` (`classification` | `regression`), `primary_metric`
   - `config_json` (split ratio, random seed, scaling, selected algorithms)
   - `status` (`created` | `queued` | `running` | `completed` | `failed` | `cancelled`)
   - `error_message` (sanitized failure summary)
   - `created_at`, `started_at`, `completed_at`
3. **`trained_models`** (Milestone 4)
   - `id` (UUID primary key)
   - `experiment_id` (FK -> `experiments.id`)
   - `algorithm_name`, `is_best_model`
   - `metrics_json` (held-out evaluation metrics and confusion matrix)
   - `feature_schema_json` (expected input column names and types)
   - `artifact_storage_key` (UUID key inside `storage/models/`)
   - `artifact_sha256` (integrity hash verified before loading)
   - `created_at`

---

## Data Hygiene Rules

- Never commit `.db` or `.sqlite3` files to Git (enforced by `.gitignore`).
- Deleting a dataset or model record must also remove its corresponding stored file via `LocalStorageService` and handle orphaned files safely.
- Future multi-user deployments will add an `owner_id` column and enforce row-level ownership checks on every query.
