# Database Design

> **Status:** SQLAlchemy 2.x + Alembic foundation, `datasets` (Migration `0001`), and `preprocessing_configurations` (Migration `0002`, Milestone 4 / `AML-040`) are **Implemented**. `experiments` and `trained_models` remain **Planned (Milestone 5+)**.

---

## 1. Architecture & Configuration

- **ORM & Migrations:** SQLAlchemy 2.x (`backend/app/core/database.py`) + Alembic (`backend/alembic/`, `backend/app/core/migrations.py`).
- **Connection URL:** Configured via `OPENAUTOML_DATABASE_URL` (defaults to local SQLite at `<OPENAUTOML_STORAGE_DIR>/openautoml.db`). Never hardcode credentials.
- **SQLite Safety & Local Concurrency:** On SQLite connections, `create_db_engine()` automatically enables:
  - `PRAGMA foreign_keys=ON`
  - `PRAGMA busy_timeout=<OPENAUTOML_SQLITE_BUSY_TIMEOUT_MS>` (default `5000`)
  - `PRAGMA journal_mode=WAL` (file-backed SQLite databases)
- **PostgreSQL Portability:** Standardized constraint naming (`NAMING_CONVENTION`), standard SQL column types (`String`, `BigInteger`, `Integer`, `DateTime(timezone=True)` via `UTCDateTime`), and Alembic `render_as_batch=True` only on SQLite.
- **Test Isolation:** Tests always run against isolated `sqlite:///:memory:` or `tmp_path` SQLite files—never against the local development database.
- **Transaction Ownership:**
  - Repositories (`backend/app/repositories/`) call `session.flush()` to validate constraints and populate defaults, but **never commit**.
  - Application services own transaction boundaries (`session.commit()` / `session.rollback()` via `DatabaseManager.session_scope()`).

---

## 2. Implemented Table: `datasets`

Migration: `backend/alembic/versions/0001_create_datasets_table.py`  
ORM Model: `backend/app/models/dataset.py` (`Dataset`)

| Column | Type | Nullable | Lifecycle | Constraints / Indexes |
| --- | --- | --- | --- | --- |
| `id` | `String(36)` | No | Auto-generated UUID4 (never derived from filename) | Primary key (`pk_datasets`) |
| `display_name` | `String(120)` | No | Required at creation; user-editable via `PATCH` | — |
| `original_filename` | `String(255)` | No | Required at creation (sanitized display name only) | — |
| `storage_key` | `String(64)` | No | Required at creation (random UUID storage key) | Unique (`uq_datasets_storage_key`), indexed (`ix_datasets_storage_key`) |
| `file_format` | `String(10)` | No | Required at creation | `CHECK (file_format IN ('csv', 'xlsx'))` |
| `file_size_bytes` | `BigInteger` | No | Required at creation | `CHECK (file_size_bytes > 0)` |
| `sha256_checksum` | `String(64)` | No | Required at creation (lowercase hex SHA-256) | Indexed (`ix_datasets_sha256_checksum`) |
| `row_count` | `Integer` | Yes | Populated after dataset validation/parsing | `CHECK (row_count IS NULL OR row_count >= 0)` |
| `column_count` | `Integer` | Yes | Populated after dataset validation/parsing | `CHECK (column_count IS NULL OR column_count >= 0)` |
| `status` | `String(20)` | No | Required (default `uploading`) | `CHECK (status IN ('uploading', 'ready', 'failed', 'deleting'))`, indexed (`ix_datasets_status`) |
| `created_at` | `UTCDateTime` | No | Auto-generated UTC timestamp | Composite index `ix_datasets_created_at_id (created_at, id)` |
| `updated_at` | `UTCDateTime` | No | Auto-generated / updated UTC timestamp | — |

**Design Rule:** Raw CSV/XLSX dataset contents are **never** stored in the database; binary files live exclusively under `LocalStorageService` referenced by `storage_key`.

---

## 2.5 Implemented Table: `preprocessing_configurations`

Migration: `backend/alembic/versions/0002_create_preprocessing_configurations_table.py`  
ORM Model: `backend/app/models/preprocessing.py` (`PreprocessingConfiguration`)

| Column | Type | Nullable | Lifecycle | Constraints / Indexes |
| --- | --- | --- | --- | --- |
| `id` | `String(36)` | No | Auto-generated UUID4 | Primary key |
| `dataset_id` | `String(36)` | No | Required | FK -> `datasets.id` (`ON DELETE CASCADE`), indexed |
| `dataset_checksum` | `String(64)` | No | Captured from dataset SHA-256 at save/update | Enables compatibility/staleness checks |
| `name` | `String(120)` | No | Required | — |
| `description` | `Text` | No | Default `""` | — |
| `schema_version` | `String(16)` | No | Default `"1.0"` | Declarative JSON schema version |
| `version` | `Integer` | No | Starts at `1`, increments on `PATCH` | `CHECK (version >= 1)` |
| `target_column` | `String(256)` | Yes | Optional protected target column | — |
| `config_json` | `Text` | No | Validated declarative JSON (zero executable code) | — |
| `created_at` / `updated_at` | `UTCDateTime` | No | UTC timestamps | Composite index `(dataset_id, updated_at, id)` |

---

## 3. Running Migrations

From `backend/` with `backend/.venv` activated:

```bash
# Apply all pending migrations to the configured database
alembic upgrade head

# Check current migration revision
alembic current
```

---

## 4. Planned Core Entities (Not Yet Implemented)

1. **`experiments`** (Milestone 3): `id`, `dataset_id` (FK -> `datasets.id`), `target_column`, `problem_type`, `primary_metric`, `config_json`, `status`, `error_message`, `created_at`, `started_at`, `completed_at`.
2. **`trained_models`** (Milestone 4): `id`, `experiment_id` (FK -> `experiments.id`), `algorithm_name`, `is_best_model`, `metrics_json`, `feature_schema_json`, `artifact_storage_key`, `artifact_sha256`, `created_at`.

---

## 5. Data Hygiene & Consistency

- Never commit `.db` or `.sqlite3` files to Git (enforced by `.gitignore`).
- **Upload consistency:** Stream upload to `LocalStorageService` -> validate -> insert DB record -> if DB commit fails, delete stored file in cleanup.
- **Delete consistency:** Transition/delete inside transaction and remove stored file via `LocalStorageService.delete_file()`; never leave active `ready` records pointing at deleted files.
