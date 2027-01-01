# Database Design

> **Status:** SQLAlchemy 2.x + Alembic foundation, `datasets` (Migration `0001`), `preprocessing_configurations` (Migration `0002`), `experiments` / `dataset_splits` / `experiment_snapshots` (Migration `0003`), `training_runs` / `training_candidates` / `training_artifacts` (Migration `0004`), `optimization_runs` / `optimization_trials` / `optimization_artifacts` (Migration `0005`), `model_evaluations` (Migration `0006`, Milestone 9), `explainability_runs` (Migration `0007`, Milestone 10 / `AML-100`), and unified background job tables `background_jobs` / `job_attempts` / `job_dependencies` / `job_events` / `scheduler_leases` (Migration `0008`, Milestone 11 / `AML-110`) are **Implemented**. Model export & prediction serving tables remain **Planned (Milestone 12+)**.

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

## 2.7 Implemented Tables: `training_runs`, `training_candidates`, `training_artifacts`

Migration: `backend/alembic/versions/0004_create_training_tables.py`  
ORM Models: `backend/app/models/training.py` (`TrainingRun`, `TrainingCandidate`, `TrainingArtifact`)

- **`training_runs`:** `id` (UUID PK), `experiment_id` (FK -> `experiments.id`, `ON DELETE CASCADE`, indexed), `snapshot_id` (FK -> `experiment_snapshots.id`, `ON DELETE SET NULL`), `dataset_id` (FK -> `datasets.id`, `ON DELETE CASCADE`, indexed), `dataset_checksum`, `split_id`, `name`, `problem_type`, `profile`, `primary_metric`, `evaluation_source`, `status` (`CHECK IN ('pending', 'running', 'cancelling', 'completed', 'partially_completed', 'failed', 'cancelled', 'interrupted')`), `current_stage`, `current_model_id`, `current_model_label`, `current_fold`, `total_folds`, `total_candidates`, `completed_candidates`, `failed_candidates`, `cancel_requested`, `worker_pid`, `run_config_json`, `snapshot_json`, `comparison_json`, `warnings_json`, `error_message`, `selected_candidate_id`, `duration_seconds`, `started_at`, `completed_at`, `created_at`, `updated_at`.
- **`training_candidates`:** `id` (UUID PK), `training_run_id` (FK -> `training_runs.id`, `ON DELETE CASCADE`, indexed), `execution_order`, `model_id`, `display_name`, `label`, `is_baseline`, `status` (`CHECK IN ('pending', 'running', 'completed', 'failed', 'cancelled', 'skipped')`), `evaluation_source`, `primary_metric_name`, `primary_metric_value`, `primary_metric_std`, `rank`, `eligible_for_ranking`, `ineligibility_reason`, `total_folds`, `successful_folds`, `failed_folds`, `hyperparameters_json`, `effective_hyperparameters_json`, `metrics_json`, `fold_results_json`, `applied_adjustments_json`, `warnings_json`, `error_code`, `error_message`, `fit_duration_seconds`, `validation_duration_seconds`, `total_duration_seconds`, `created_at`, `updated_at`.
- **`training_artifacts`:** `id` (UUID PK), `training_run_id`, `candidate_id`, `experiment_id`, `dataset_id` (FKs `ON DELETE CASCADE`), `dataset_checksum`, `split_id`, `model_id`, `storage_key` (unique internal key in `LocalStorageService("models")`, never exposed via API), `sha256_checksum`, `size_bytes` (`CHECK size_bytes > 0`), `refit_partitions_json`, `refit_row_count`, `held_out_test_row_count`, `metadata_json`, `created_at`.

**Design Rule:** Serialized model binaries are NEVER stored in SQLite; compressed joblib bundles live strictly under `LocalStorageService("models")` verified by `sha256_checksum` before any deserialization.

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

1. **`prediction_jobs`** (Milestone 11+): Audited batch/single prediction requests linked to verified `training_artifacts.id` / `optimization_artifacts.id`.

---

## 5. Data Hygiene & Consistency

- Never commit `.db` or `.sqlite3` files to Git (enforced by `.gitignore`).
- **Upload consistency:** Stream upload to `LocalStorageService` -> validate -> insert DB record -> if DB commit fails, delete stored file in cleanup.
- **Delete consistency:** Transition/delete inside transaction and remove stored file via `LocalStorageService.delete_file()`; never leave active `ready` records pointing at deleted files.

---

## Supervised Training Tables (Migration `0004` — Reused Across Milestones 6–7)

- `training_runs`: Persists both classification and regression runs via task-agnostic `problem_type`, `primary_metric`, `profile`, `status`, `run_config_json`, `snapshot_json`, and `comparison_json`. Supports indexed filtering by `experiment_id`, `dataset_id`, `problem_type`, and `status`.
- `training_candidates`: Persists per-candidate execution metadata, ranking (`rank`, `eligible_for_ranking`), fold results (`fold_results_json`), and `metrics_json` (which stores classification `label_mapping` or regression `target_metadata`, `target_transform_method`, and bounded `diagnostics` payloads without requiring a breaking schema migration).
- `training_artifacts`: Persists metadata and SHA-256 checksums for refitted classification and regression pipeline artifacts stored inside `LocalStorageService("models")` (internal `storage_key` is never exposed in API responses).

---

## 2.8 Implemented Tables: `optimization_runs`, `optimization_trials`, `optimization_artifacts` (Migration `0005` — Milestone 8)

Migration: `backend/alembic/versions/0005_create_optimization_tables.py` (revises `0004_create_training_tables`)  
ORM Models: `backend/app/models/optimization.py` (`OptimizationRun`, `OptimizationTrial`, `OptimizationArtifact`)

- **`optimization_runs`:** Persists run metadata, `method` (`grid_search`/`random_search`/`optuna_tpe`), `profile`, `problem_type`, `primary_metric`, `direction`, `status` (`pending`/`queued`/`running`/`cancelling`/`completed`/`partially_completed`/`failed`/`cancelled`/`interrupted`), trial progress counters (`max_trials`, `completed_trials`, `failed_trials`, `pruned_trials`), `best_trial_id`, `best_score`, continuation tracking (`resumed_count`, `resume_note`), `run_config_json`, `snapshot_json`, `work_estimate_json`, and `ranking_summary_json`.
- **`optimization_trials`:** Persists per-trial `trial_number`, `model_id`, `is_baseline`, `is_default_reference`, `status` (`completed`/`pruned`/`failed`/`cancelled`), `primary_metric_value`, `primary_metric_std`, `rank`, `eligible_for_ranking`, `hyperparameters_json`, `effective_hyperparameters_json`, `early_stopping_json`, `pruning_reason`, `metrics_json`, and `fold_results_json`. Individual trials never persist `.joblib` binaries.
- **`optimization_artifacts`:** Persists development-only refit artifact metadata and SHA-256 checksums (`storage_key` stored internally in `LocalStorageService("models")`, never exposed via API).

**Single-DB State Policy (ADR-010):** OpenAutoML's SQLite database is the sole authoritative state store for all optimization runs, including optional Optuna TPE studies (which execute in-memory inside the worker without creating secondary SQLite databases).

---

## 2.9 Implemented Table: `model_evaluations` (Migration `0006` — Milestone 9)

Migration: `backend/alembic/versions/0006_create_evaluation_tables.py` (revises `0005_create_optimization_tables`)  
ORM Model: `backend/app/models/evaluation.py` (`ModelEvaluation`)

- **`model_evaluations`:** Persists unified classification and regression evaluation metadata (`experiment_id`, `snapshot_id`, `dataset_id`, `dataset_checksum`, `split_id`, `training_run_id`, `optimization_run_id`, `candidate_or_trial_id`, `artifact_id`, `artifact_source`, `model_id`, `display_name`, `name`, `problem_type`, `evaluation_source`, `primary_metric`, `primary_metric_value`, `status`, `is_immutable`, `idempotency_fingerprint`, `n_observations`, `unique_observations`, `duration_seconds`, `cancel_requested`, `worker_pid`), compact JSON summaries (`evaluation_config_json`, `threshold_config_json`, `calibration_config_json`, `metrics_summary_json`, `diagnostics_summary_json`, `insights_json`, `test_reuse_json`, `software_versions_json`, `warnings_json`), and internal `diagnostics_storage_key` (never exposed via API).
- **Immutability & Idempotency:** Completed `held_out_test` evaluations set `is_immutable = True`, and `SQLAlchemyEvaluationRepository.update_fields()` raises `DatabaseError` on any attempted overwrite. Equivalent submissions deduplicate via unique/indexed `idempotency_fingerprint`, and `(dataset_id, split_id, evaluation_source, status)` indexes power fast cross-run held-out test-reuse tracking.
- **Bounded Diagnostic Blob Storage:** Full diagnostic JSON payloads (`<= 10 MiB`, strict `allow_nan=False`) are written atomically via `LocalStorageService("reports")` referenced only by `diagnostics_storage_key`.

---

## 2.10 Implemented Table: `explainability_runs` (Migration `0007` — Milestone 10)

Migration: `backend/alembic/versions/0007_create_explainability_tables.py` (revises `0006_create_evaluation_tables`)  
ORM Model: `backend/app/models/explainability.py` (`ExplainabilityRun`)

- **`explainability_runs`:** Persists XAI run metadata (`dataset_id` FK `ON DELETE CASCADE`, `experiment_id` FK `ON DELETE CASCADE`, optional `evaluation_id` FK -> `model_evaluations.id` `ON DELETE SET NULL`, `artifact_id`, `artifact_source`, `model_id`, `model_display_name`, `problem_type`, `split_id`, `status` with CHECK constraint, `worker_pid`, `cancel_requested`, `error_message`, `duration_seconds`), structured JSON metadata (`requested_methods_json`, `available_sections_json`, `data_selection_json`, `parameters_json`, `feature_lineage_json`, `insights_json`, `evaluation_context_json`, `warnings_json`, `dependency_versions_json`), and internal `results_storage_key` + `results_sha256` (never exposed via API).
- **SHA-256 Verified Section Blobs:** Full explanation section payloads are stored atomically via `LocalStorageService("reports")` and verified by `results_sha256` on every read, with cleanup on DB persistence failure.

---

## 2.11 Implemented Tables: Unified Job Management (Migration `0008` — Milestone 11)

Migration: `backend/alembic/versions/0008_create_job_management_tables.py` (revises `0007_create_explainability_tables`)  
ORM Models: `backend/app/models/job.py` (`BackgroundJob`, `JobAttempt`, `JobDependency`, `JobEvent`, `SchedulerLease`)

- Provides durable SQLite job queuing, fencing-token attempt auditing, dependency DAG edges, redacted lifecycle events, and single-scheduler coordination across all OpenAutoML background workloads.

---

## 2.12 Implemented Tables: Experiment Lifecycle, Versioning, Model Registry & Reproducibility (Migration `0009` — Milestone 12)

Migration: `backend/alembic/versions/0009_create_lifecycle_and_registry_tables.py` (revises `0008_create_job_management_tables`)  
ORM Models: `backend/app/models/lifecycle.py` + additive columns on `experiments` (`dataset_version_id`, `is_archived`, `archived_at`, `is_pinned`, `notes`)

- **`dataset_versions`:** Immutable dataset versions (`version_number`, `storage_key`, `sha256_checksum`, `schema_fingerprint`, `schema_json`, `status` in `active`/`archived`/`missing`) with unique `(dataset_id, version_number)`.
- **`configuration_versions`:** Immutable versioned config snapshots across `preprocessing`, `experiment`, `training`, `optimization`, `evaluation`, and `explainability`.
- **`registered_models`, `model_versions`, `model_lifecycle_events`:** Logical models, zero-copy immutable versions referencing trusted `training_artifacts` / `optimization_artifacts` (enforcing unique sequential version numbers & SHA-256 checksums), mutable `preferred_version_id` alias, and full lifecycle transition history.
- **`environment_snapshots`, `reproduction_runs`:** Captured local runtime/package snapshots (zero secrets/paths) and controlled reproduction records linking reference runs, manifests, M11 background jobs, and verification reports.
- **`entity_tags`, `entity_notes`, `experiment_activity_events`:** Normalized tags, sanitized categorized notes, and lightweight user/system experiment timeline events.

---

## 2.13 Implemented Tables: Local Prediction History & Model Exports (Migration `0010` — Milestone 13)

Migration: `backend/alembic/versions/0010_create_inference_and_export_tables.py` (revises `0009_create_lifecycle_and_registry_tables`)  
ORM Models: `backend/app/models/inference.py` (`PredictionRun`, `ModelExport`)

- **`prediction_runs`:** Persists privacy-aware single and batch prediction runs (`model_version_id`, `registered_model_id`, `registered_model_name`, `model_version_number`, `artifact_id`, `artifact_source`, `artifact_checksum`, `experiment_id`, `problem_type`, `target_column`, `prediction_mode` in `single`/`batch`, `failure_policy` in `strict`/`partial`, `status`, `background_job_id`, row counters, `retain_raw_inputs` defaulting to `False`, `include_input_columns_in_export`, internal `input_storage_key`/`result_storage_key`, `result_sha256`, `warnings_summary_json`, `result_summary_json`, `retention_policy_json`, `duration_seconds`).
- **`model_exports`:** Persists portable model export jobs and artifacts (`model_version_id`, `registered_model_id`, `artifact_id`, `artifact_source`, `artifact_checksum`, `export_format` in `openautoml_package`/`python_pipeline`/`onnx`/`metadata_only`, `status`, `background_job_id`, `export_config_json`, `manifest_json`, `parity_verification_json`, internal `storage_key`, `download_filename`, `file_size_bytes`, `sha256_checksum`, `duration_seconds`). Both tables strictly omit internal `storage_key`s from API responses and clean up local files on delete.
