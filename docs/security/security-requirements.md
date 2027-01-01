# Security Requirements

This checklist tracks concrete security requirements across OpenAutoML milestones.

## Implemented (Milestones 1.1 & 2A / AML-020)

- [x] Environment-driven configuration with safe defaults (`backend/app/core/config.py`, `.env.example`), including `OPENAUTOML_DATABASE_URL` and `OPENAUTOML_MAX_TOTAL_STORAGE_MB`.
- [x] Production mode blocks `OPENAUTOML_DEBUG=true`.
- [x] Restrictive CORS defaults (`allow_credentials=False`, explicit methods and headers).
- [x] Consistent `ServiceError` + generic HTTP 500 JSON error responses without stack trace or OS path leakage.
- [x] Parameterized SQLAlchemy 2.x ORM queries and repository boundary (`backend/app/repositories/dataset_repository.py`); SQLite `foreign_keys=ON`, `busy_timeout`, and WAL mode.
- [x] Containment-enforced `LocalStorageService` (`backend/app/core/storage.py`):
  - Random UUID4 storage keys (original filenames sanitized for display metadata only).
  - Canonical `is_relative_to()` traversal protection.
  - Explicit symlink refusal (`is_symlink()` + POSIX `O_NOFOLLOW`).
  - Atomic exclusive file creation (`O_CREAT | O_EXCL`) preventing unintended overwrites.
  - Incremental streaming per-file size limit and total storage capacity limit (`OPENAUTOML_MAX_TOTAL_STORAGE_MB`), with automatic partial-file cleanup on failure.
  - Structured handling of `PermissionError` and `ENOSPC` disk-full errors.
  - API-safe `StoredFileMetadata` excluding absolute OS paths, plus safe `cleanup_temporary()`.
- [x] Public dataset metadata schemas (`DatasetMetadataResponse`) omit `storage_key` and filesystem paths.
- [x] Dataset loader rejects unsupported extensions, zero-byte files, oversized files, NUL-byte disguised binaries, excessive rows/columns, XLSX zip-slip entries, excessive ZIP members, excessive uncompressed size, and zip-bomb compression ratios.
- [x] Strict RFC 8259 JSON serialization handling `NaN`, `NaT`, `pd.NA`, `±Infinity`, dates, `Decimal`, bytes, and arbitrary objects.
- [x] CI workflow with minimal permissions (`contents: read`), Ruff security rules (`S`), `pip-audit`, and `npm audit`.

## Implemented in Milestone 2B & 2C (`AML-021` & `AML-022`)

- [x] **AML-021 (Upload & Lifecycle):**
  - Streams `UploadFile` through `LocalStorageService.save_stream()` enforcing byte limits incrementally without buffering unbounded payloads in memory.
  - Cleans up stored files whenever validation or DB commit fails (`try/except` rollback cleanup).
  - Sets safe download headers on `GET /api/datasets/{dataset_id}/download`: `Content-Disposition: attachment; filename="<sanitized_original_filename>"`, `X-Content-Type-Options: nosniff`, and `Cache-Control: no-store`.
  - Transitions records to `deleting`, deletes stored file via `LocalStorageService.delete_file()`, then deletes DB record without leaving active dangling records.
- [x] **AML-022 (Preview & Analysis):**
  - Accesses files strictly through `DatasetAccessService` (enforcing UUID validation, `status == "ready"`, and safe storage resolution).
  - Enforces bounded preview window (`1 <= page_size <= 100`, `offset >= 0`) to prevent oversized JSON payloads.
  - Renders untrusted cell values strictly as plain escaped text in React (zero `dangerouslySetInnerHTML`, verified by XSS test).
  - Verifies live DB/storage state before every in-process `AnalysisCache` lookup.

## Implemented in Milestone 3 (`AML-030` — Exploratory Data Analysis)

- [x] Strict Pydantic request validation (`extra="forbid"`) enforcing bounded histogram bins (`2..100`), scatter points (`10..5000`), correlation matrix size (`2..40`), missingness matrix size (`1..200` × `1..30`), IQR multiplier (`0.5..10.0`), Z-score threshold (`1.0..10.0`), and finite percentiles (`0..100`).
- [x] Read-only guarantee verified by SHA-256 checksum invariance on stored dataset files before and after all EDA operations.
- [x] AST security test enforcing zero `eval`/`exec`/`pickle`/`joblib`/`subprocess` usage and zero FastAPI/SQLAlchemy imports inside `backend/app/ml_engine/eda/`.
- [x] Exported CSV statistical summaries neutralize spreadsheet formula injection (`=`, `+`, `-`, `@`, `\t`, `\r`, `\n`, and leading whitespace before formula chars), exclude raw dataset rows, sanitize attachment filenames, and set `X-Content-Type-Options: nosniff` + `Cache-Control: no-store`.
- [x] Live dataset existence and `ready` status verified before every in-process `EDACache` read so deleted datasets never return stale data.
- [x] All uploaded column names and cell labels rendered strictly as plain text in custom SVG and React components (zero `dangerouslySetInnerHTML`, verified by XSS tests).

## Implemented in Milestone 4 (`AML-040` — Data Preprocessing & Feature Engineering)

- [x] Allowlisted declarative operations only (`OPERATION_CATALOG`) with `extra="forbid"`, JSON nesting depth cap (`<= 6`), step count cap (`<= 30`), generated feature cap (`<= 500`), dense one-hot memory guard (`<= 5,000,000` cells), and polynomial bounds (`degree <= 3`, `<= 5` cols).
- [x] AST security test verifying zero `eval`, `exec`, `compile`, `__import__`, `pickle`, `joblib`, `subprocess`, `fastapi`, or `sqlalchemy` usage inside `backend/app/ml_engine/preprocessing/`.
- [x] Configuration import (`POST /api/datasets/{id}/preprocessing/configurations/import`) enforces `256 KiB` size cap and rejects `.pkl`, `.pickle`, `.joblib`, binary NUL bytes, and non-finite JSON constants.
- [x] Configuration export sets sanitized ASCII attachment filenames, `X-Content-Type-Options: nosniff`, and `Cache-Control: no-store`.
- [x] Original uploaded dataset files remain bit-for-bit unchanged (verified via SHA-256 invariance tests).
- [x] Preview-fitted parameters are strictly ephemeral and never stored or reused for model training; protected `target_column` cannot be mutated by feature transformations.

## Implemented in Milestone 5 (`AML-050` — ML Problem Configuration & Reproducible Data Splitting)

- [x] Strict Pydantic v2 configuration schemas (`extra="forbid"`) bounding CV folds (`2..20`), repeats (`2..10`), additional metrics (`<= 10`), split proportions (`test_size < 0.5`), temporal gaps, and local resource limits (`duration <= 7200s`, `workers <= 16`, `memory <= 32768 MB`, `candidates <= 25`).
- [x] Static AST security test verifying zero `eval`, `exec`, `compile`, `__import__`, `pickle`, `joblib`, `subprocess`, `fastapi`, `starlette`, `sqlalchemy`, or `alembic` usage inside `backend/app/ml_engine/experiments/`.
- [x] Compact split manifests persisted via `LocalStorageService("reports")` (UUID storage keys, symlink refusal, containment checks), never exposing `manifest_storage_key` or OS paths in API payloads or errors.
- [x] Every split manifest load verifies both `manifest_sha256` and `dataset_checksum`, safely rejecting tampered or corrupted JSON files before reuse; experiment deletion cleans up manifest files on disk without touching datasets or preprocessing configurations.
- [x] Path-traversal and SQL-injection-shaped experiment/dataset identifiers rejected with clean `404`/`422` responses without stack traces or internal paths; zero fake `/train` endpoints exposed.

## Implemented in Milestone 6 (`AML-060` — Classification Training Engine)

- [x] Allowlisted static estimator factory (`classification/factory.py`) and authoritative model registry (`classification/models.py`) rejecting arbitrary Python import paths, unknown hyperparameters, extra Pydantic fields, and runaway complexity/duration budgets.
- [x] Static AST security test verifying zero `eval`, `exec`, `compile`, `__import__`, `pickle`, `joblib`, `subprocess`, `fastapi`, `starlette`, `sqlalchemy`, or `alembic` usage inside `backend/app/ml_engine/training/`.
- [x] Isolated local subprocess worker execution (`training_executor.py`, `training_worker.py`) with bounded concurrency (`MAX_CONCURRENT_TRAINING_RUNS = 1`), nested-thread caps (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), safe cancellation, startup interrupted-run recovery, and storage-path redaction in persisted error messages.
- [x] Trusted internal model artifact store (`training_artifact_store.py`) inside `LocalStorageService("models")` enforcing `MAX_ARTIFACT_SIZE_BYTES` (100 MiB), omitting `storage_key` and OS paths from API payloads, verifying SHA-256 checksum BEFORE any `joblib.load()`, and refusing arbitrary user-uploaded `.pkl`/`.joblib` files.

## Required in Milestones 7+ (Regression, Export & Prediction)

- [x] Run training asynchronously with timeouts and bounded concurrency so normal API requests stay responsive.
- [x] Compute and store SHA-256 checksums for every stored model artifact; verify before loading.
- [x] Never accept arbitrary user-uploaded `.pkl`/`.joblib` files.
- [ ] Validate prediction input columns/types strictly against stored `input_features` schema when prediction endpoints are added.
- [x] Sanitize CSV statistical report exports against spreadsheet formula injection (apply same safeguard to future model/evaluation exports).

## Required Before Any Public / Multi-User Deployment

- [ ] Authentication and session/token security.
- [ ] Per-user authorization checks on every dataset, experiment, and model ID (prevent IDOR).
- [ ] HTTPS/TLS termination, CSRF protection if cookies are introduced, and API rate limiting.
- [ ] Explicit data retention and deletion policies.

## Supervised Training & Numerical Execution Hardening (Milestones 6–7)

- [x] Pure `ml_engine/training/**` (including `classification/` and `regression/`) statically audited via AST for zero `eval`/`exec`/`pickle`/`joblib`/`subprocess`/web/DB imports.
- [x] Strict allowlist-only estimator instantiation (`factory.py`) and cross-task / parameter-range / target-transform validation (`configuration.py`).
- [x] Non-finite JSON inputs (`NaN`, `Infinity`, `1e500`) sanitized in FastAPI's `RequestValidationError` handler to return RFC 8259-compliant HTTP 422 without HTTP 500 crashes or tracebacks.
- [x] Internal refitted pipeline artifacts (`TrainingArtifactStore`) verified by SHA-256 BEFORE any `joblib.load()`, with `storage_key` and filesystem paths excluded from API responses; no arbitrary model upload/import endpoint exists.

## Implemented in Milestone 8 (`AML-080` — Automated Hyperparameter Optimization)

- [x] Pure `ml_engine/optimization/**` statically AST-audited for zero `eval`, `exec`, `compile`, `__import__`, `pickle`, `joblib`, `subprocess`, `fastapi`, `starlette`, `sqlalchemy`, `requests`, `urllib`, `socket`, or `http` imports/calls.
- [x] Strict Pydantic v2 optimization schemas (`extra="forbid"`) enforcing hard resource caps (`max_trials <= 500`, `max_trials_per_model <= 200`, `max_grid_combinations <= 500`, `max_duration_seconds <= 7200`, `max_models <= 10`, `max_cpu_workers <= 8`) and pre-flight grid-explosion guards.
- [x] Search space overrides validated strictly against registry allowlists, parameter bounds, valid distributions, finite floats, and task-family compatibility; cross-task and path-traversal/SQLi identifiers rejected cleanly with 404/422.
- [x] Portable JSON configuration import (`POST /api/optimization/configs/validate-import`) parses declarative JSON strictly with zero code execution.
- [x] Exported CSV optimization reports neutralize spreadsheet formula injection (`=`, `+`, `-`, `@`, `\t`, `\r`) and set `X-Content-Type-Options: nosniff`; JSON exports and all API responses omit `storage_key` and OS filesystem paths.
- [x] Single-DB state policy (ADR-010): optional Optuna TPE studies execute strictly in-memory inside the isolated subprocess worker; individual trials never persist `.joblib` binaries, and development-only refit artifacts undergo SHA-256 verification before any `joblib.load()`.

## Implemented in Milestone 9 (`AML-090` — Comprehensive Model Evaluation & Comparison)

- [x] Pure `ml_engine/evaluation/**` statically AST-audited for zero `eval`, `exec`, `compile`, `__import__`, `pickle`, `joblib`, `subprocess`, `fastapi`, `starlette`, `sqlalchemy`, `requests`, `urllib`, `socket`, or `http` imports/calls.
- [x] Trusted internal artifacts undergo SHA-256 verification BEFORE any `joblib.load()`; tampered artifacts transition evaluations cleanly to `failed` with host filesystem paths redacted via `_redact_paths()` (covering both `storage_dir` and arbitrary OS path regex scrubbing).
- [x] Invalid, path-traversal, and SQL-injection-shaped evaluation/artifact/dataset/split identifiers return safe HTTP `404`/`422` without stack traces or internal paths; incompatible task diagnostic endpoints return HTTP `422`.
- [x] `diagnostics_storage_key`, `storage_key`, and OS filesystem paths are strictly omitted from all API responses and generated reports; bounded diagnostic payloads (`<= 10 MiB`) live inside `LocalStorageService("reports")`.
- [x] Downloadable reports (`GET /api/evaluations/{id}/report`) enforce `MAX_REPORT_BYTES`, neutralize CSV formula injection (`=`, `+`, `-`, `@`, `\t`, `\r`), escape all untrusted strings in HTML reports, exclude raw dataset rows, redact sensitive feature columns in error examples, and set `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, and `Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'` on HTML downloads.

## Implemented in Milestone 10 (`AML-100` — Explainable AI)

- [x] Pure `ml_engine/explainability/**` statically AST-audited for zero `eval`, `exec`, `compile`, `__import__`, `pickle`, `joblib`, `subprocess`, `fastapi`, `starlette`, `sqlalchemy`, `alembic`, `requests`, `urllib`, `socket`, or `http` imports/calls.
- [x] Strict Pydantic v2 schemas (`extra="forbid"`) bound computation (`background_sample_size <= 500`, `explain_sample_size <= 500`, `permutation_repeats <= 20`, `pdp_grid_resolution <= 50`, `ice_max_curves <= 100`, `lime_num_samples <= 2000`, `MAX_KERNEL_SHAP_BACKGROUND = 50`).
- [x] Trusted artifacts and persisted XAI results blobs are verified via SHA-256 before deserialization/loading; tampered artifacts return HTTP `409` with host filesystem paths redacted; worker failures scrub `storage_dir` and absolute OS paths before persisting `error_message`; `results_storage_key` is omitted from all API responses.
- [x] Standalone and combined XAI report endpoints (`/export`, `/combined-report`) neutralize CSV formula injection, escape all untrusted HTML strings, and set `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, and strict `Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'` on HTML downloads.

## Implemented in Milestone 11 (`AML-110` — Advanced Background Execution & Unified Job Management)

- [x] Pure `backend/app/jobs/**` statically AST-audited (`test_jobs_security.py`) for zero `shell=True`, `eval`, `exec`, `os.system`, `pickle`, `shutil.rmtree`, or FastAPI/Starlette imports.
- [x] Subprocess workers execute strictly from the fixed `ALLOWED_WORKER_MODULES` allowlist with regex-validated CLI identifiers (`validate_worker_identifier`), `shell=False`, POSIX process-group isolation (`start_new_session=True`, `os.killpg`), and anti-nested-parallelism BLAS thread caps (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS`).
- [x] Cryptographic per-attempt `ownership_token` fencing tokens verified via constant-time comparison on heartbeats and terminal writes; Linux `/proc/<pid>/stat` start-tick verification guards against OS PID reuse before signalling or preserving live processes.
- [x] Bounded durable queue capacity (`max_queued_jobs`) prevents local queue exhaustion DoS; single-scheduler `SchedulerLease` prevents duplicate local schedulers.
- [x] Worker logs (256 KiB cap) and structured `job_events` scrub `storage_dir`, arbitrary OS filesystem paths, Bearer tokens, passwords/API keys/secrets, and oversized raw-row dumps; API responses omit `log_storage_key` and internal paths.
- [x] Held-out test evaluations cannot be automatically triggered by job dependencies without explicit `confirmed_held_out_evaluation=True`, and completed immutable held-out evaluations are blocked from retry/resume (`HTTP 409`).
- [x] `PATCH /api/system/settings` uses strict `extra="forbid"` allowlisting of live-tunable resource bounds only, locking security controls (`sha256`, worker allowlist, `shell=False`, held-out confirmation, CORS) and restart-only infrastructure paths (`database_url`, `storage_dir`).
- [x] `JobStorageMaintenanceService` cleans expired temp/log/event records strictly inside `LocalStorageService` containment boundaries (zero `shutil.rmtree`, refuses symlinks) while checking active worker IDs and DB references across datasets, splits, model artifacts, evaluations, and XAI runs.

## Implemented in Milestone 12 (`AML-120` — Experiment Management, Model Registry & Reproducibility)

- [x] Pure `backend/app/lifecycle/**` statically AST-audited (`test_lifecycle_architecture.py`, `test_lifecycle_security.py`) for zero `fastapi`, `starlette`, `pickle`, `joblib`, `subprocess`, `eval`, `exec`, or `__import__` imports/calls.
- [x] Untrusted experiment/manifest JSON import (`POST /api/experiments/import`) enforces a 512 KiB cap, rejects `.pkl`/`.pickle`/`.joblib` filenames, NUL bytes, non-finite `NaN`/`Infinity`, and forbidden keys (`__reduce__`, `storage_key`), and enforces an explicit user review confirmation gate (`confirmed_review=True`) before creating a fresh local `draft` experiment.
- [x] Model Registry strictly forbids arbitrary external binary uploads, registers only trusted internal artifacts verified by SHA-256 before registration and on demand (`GET /api/models/versions/{id}/integrity`), and explicitly discloses that local lifecycle labels do not constitute production deployment approval.
- [x] Environment snapshots (`collect_runtime_environment`) and experiment exports (`json_config`, `reproduction_manifest`, `csv_metrics`, `markdown`) never leak environment variable secrets, OS filesystem paths, `storage_key`s, raw dataset rows, or model binaries; CSV exports neutralize spreadsheet formula injection (`=`, `+`, `-`, `@`, `\t`, `\r`) and download endpoints set `X-Content-Type-Options: nosniff` and `Cache-Control: no-store`.
- [x] Tags and notes (`OrganizationService`) strip/reject `<script>`, `<img>`, `javascript:`, and inline `on*=` XSS payloads.
- [x] Reference-aware deletion guards (`ReferenceLifecycleService`) return `HTTP 409 ARTIFACT_REFERENCE_CONFLICT` when deleting artifacts or dataset versions referenced by active background jobs or non-archived registered model versions, preserving immutable evaluation audit records.

## Implemented in Milestone 13 (`AML-130` — Model Export, Prediction & Local Inference)

- [x] Pure `backend/app/inference/**` statically AST-audited (`test_inference_architecture.py`, `test_inference_security.py`) for zero `fastapi`, `starlette`, `subprocess`, `pickle`, `shelve`, `eval`, `exec`, `__import__`, `os.system`, or `os.popen` imports/calls.
- [x] Arbitrary external `.pkl`/`.joblib` model upload/import remains strictly disabled; batch uploads reject `.pkl`/`.joblib` cleanly and translate malformed CSV/XLSX `DatasetError`s to HTTP `400`/`422` with guaranteed temporary file cleanup.
- [x] Trusted registered model artifacts undergo SHA-256 verification **before** any `joblib.load()`—including cache invalidation in `BoundedArtifactModelCache` upon disk tampering—and `archived` model versions are blocked by default (`HTTP 409`) unless explicitly overridden (`allow_archived=True`).
- [x] Single and batch inputs are strictly validated (wrong types, `NaN`/`Infinity`, NUL bytes, strings `> 10,000` chars, unknown fields rejected cleanly with HTTP `422` and zero stack trace or OS path leakage).
- [x] Privacy-by-default prediction history (`retain_raw_inputs=False`) excludes raw input values from both `result_summary_json` and persisted `warnings_summary_json`; batch input files are deleted immediately after processing unless retention is explicitly requested.
- [x] Downloadable batch prediction results neutralize spreadsheet formula injection (`=`, `+`, `-`, `@`) across **both** CSV and XLSX formats (`20 MiB` cap), and portable model package ZIP exports contain zero raw training rows, zero secrets, zero host OS paths, zero internal `storage_key`s, explicit `JOBLIB_SECURITY_WARNING` disclosures, `checksums.json`, and `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, `Content-Disposition: attachment` download headers.
