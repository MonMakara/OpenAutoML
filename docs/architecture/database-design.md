# Database Design

> **Status:** SQLAlchemy 2.x + Alembic foundation, `datasets` (Migration `0001`), `preprocessing_configurations` (Migration `0002`, Milestone 4 / `AML-040`), and `experiments`, `dataset_splits`, `experiment_snapshots` (Migration `0003`, Milestone 5 / `AML-050`) are **Implemented**. `training_runs` and `trained_models` remain **Planned (Milestone 6+)**.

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

## 2.6 Implemented Tables: `experiments`, `dataset_splits`, `experiment_snapshots`

Migration: `backend/alembic/versions/0003_create_experiments_and_splits_tables.py`  
ORM Models: `backend/app/models/experiment.py` (`Experiment`, `DatasetSplit`, `ExperimentSnapshot`)

- **`experiments`:** `id` (UUID PK), `dataset_id` (FK -> `datasets.id`, `ON DELETE CASCADE`, indexed), `dataset_checksum` (`String(64)`), `preprocessing_config_id` (FK -> `preprocessing_configurations.id`, `ON DELETE SET NULL`), `preprocessing_config_version`, `name` (`String(120)`), `description`, `target_column`, `problem_type` (`CHECK IN ('binary_classification', 'multiclass_classification', 'regression')`), `status` (`CHECK IN ('draft', 'invalid', 'ready_for_training')`), `schema_version`, `version` (`CHECK version >= 1`), `latest_split_id`, `config_json`, `created_at`, `updated_at`.
- **`dataset_splits`:** `id` (UUID PK), `experiment_id` (FK -> `experiments.id`, `ON DELETE CASCADE`, indexed), `dataset_id` (FK -> `datasets.id`, `ON DELETE CASCADE`), `dataset_checksum`, `experiment_version`, `mode`, `strategy`, `random_state`, `manifest_storage_key` (unique, internal storage key under `LocalStorageService("reports")`, never exposed in API responses), `manifest_sha256`, `train_count`, `validation_count`, `test_count`, `excluded_count`, `quality_summary_json`, `created_at`.
- **`experiment_snapshots`:** `id` (UUID PK), `experiment_id` (FK -> `experiments.id`, `ON DELETE CASCADE`, indexed), `dataset_id` (FK -> `datasets.id`, `ON DELETE CASCADE`), `dataset_checksum`, `experiment_version`, `split_id`, `snapshot_sha256`, `snapshot_json` (frozen experiment + embedded preprocessing snapshot), `created_at`.

**Design Rule:** Split row-index manifests are stored as compact JSON files via `LocalStorageService("reports")` (never duplicating CSV/XLSX data or storing giant index blobs in SQLite) and verified via `manifest_sha256` and `dataset_checksum` on every load. Deleting an `Experiment` cascades child records and removes manifest files while preserving the parent `Dataset` and `PreprocessingConfiguration`.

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

1. **`training_runs`** (Milestone 6): `id`, `experiment_id` (FK -> `experiments.id`), `snapshot_id` (FK -> `experiment_snapshots.id`), `split_id` (FK -> `dataset_splits.id`), `status`, `progress_json`, `error_message`, `started_at`, `completed_at`.
2. **`trained_models`** (Milestone 6–7): `id`, `training_run_id` (FK -> `training_runs.id`), `algorithm_name`, `is_best_model`, `metrics_json`, `feature_schema_json`, `artifact_storage_key`, `artifact_sha256`, `created_at`.

---

## 5. Data Hygiene & Consistency

- Never commit `.db` or `.sqlite3` files to Git (enforced by `.gitignore`).
- **Upload consistency:** Stream upload to `LocalStorageService` -> validate -> insert DB record -> if DB commit fails, delete stored file in cleanup.
- **Delete consistency:** Transition/delete inside transaction and remove stored file via `LocalStorageService.delete_file()`; never leave active `ready` records pointing at deleted files.
