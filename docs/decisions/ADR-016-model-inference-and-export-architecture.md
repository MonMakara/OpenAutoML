# ADR-016: Model Inference, Prediction and Safe Model Export Architecture

- **Status:** Accepted
- **Date:** 2027-01-01
- **Task:** Milestone 13 (`AML-130`)

## Context

Milestones 1–12 established dataset versioning, leakage-safe scikit-learn preprocessing (`TabularPreprocessor`), classification and regression training (`TrainingArtifactStore` with SHA-256-verified `.joblib` bundles), hyperparameter optimization, comprehensive evaluation (calibration & classification thresholds), explainable AI (local/global explanations), unified background job execution (`UnifiedJobRuntime`), and the centralized Model Registry (`RegisteredModel`, immutable `ModelVersion`, Model Cards, Lineage DAG).

Milestone 13 enables users to generate validated single and batch predictions, inspect local prediction explanations, track privacy-aware prediction history, and export portable model packages and integration examples—strictly within OpenAutoML's trusted local single-user security model.

## Decision

1. **Pure `backend/app/inference/` Domain Package:**
   - All inference resolution, schema derivation, input validation, fitted pipeline execution, warnings, batch chunking, explanation bridging, export capability registry, portable packaging, optional ONNX conversion, parity verification, and example generation reside under `backend/app/inference/`.
   - `backend/app/inference/` **must never** import `fastapi`, `starlette`, `subprocess`, or call `eval`/`exec`/`pickle`.
   - Trusted artifact deserialization flows exclusively through the existing `ClassificationArtifactStore.load_verified_artifact()`, which verifies SHA-256 integrity BEFORE calling `joblib.load()`.
2. **Immutable Version Resolution & Bounded Integrity-Keyed Cache:**
   - Mutable aliases (`preferred`) resolve to an immutable `model_version_id`, `artifact_id`, and `artifact_checksum` before execution begins; active batch jobs are pinned to that resolved version even if `preferred` later changes.
   - An optional bounded in-process LRU cache keys entries strictly by `(artifact_source, artifact_id, artifact_checksum)` and never bypasses lifecycle or checksum checks.
3. **Training-Inference Consistency (Zero-Refit Guarantee):**
   - Inference always executes the complete fitted preprocessing + estimator pipeline (`TabularPreprocessor` + fitted estimator / `TransformedTargetRegressor`) without refitting, without training-only resampling, and without silently dropping rows.
   - Classification preserves class label mapping, probability column ordering, optional calibrated probabilities, and registered decision thresholds; regression preserves target inverse transformations and original target units.
4. **Unified Job Manager Integration (No Competing Workers):**
   - Long-running batch prediction jobs and model export jobs execute through Milestone 11's `UnifiedJobRuntime` via allowlisted `job_task_worker.py` (`task_kind="batch_prediction"` / `"model_export"`), inheriting durable SQLite queuing, heartbeats, cancellation, timeouts, and startup recovery.
5. **Additive Persistence (`0010_create_inference_and_export_tables`):**
   - Adds `prediction_runs` (privacy-by-default: raw single-prediction inputs are not stored unless explicitly opted in) and `model_exports` (checksum, format, parity verification summary, downloadable storage key excluded from API responses).
6. **Honest Multi-Format Export & Security Boundaries:**
   - Supports `openautoml_package` (ZIP archive with manifest, model card, schemas, SHA-256 checksums, requirements, trusted pipeline, synthetic examples), `python_pipeline` (trusted fitted pipeline + wrapper docs), optional `onnx` (only when `onnx`/`skl2onnx`/`onnxruntime` are installed AND pipeline components are faithfully convertible—never silently dropping preprocessing), and `metadata_only` (declarative JSON + Model Card).
   - Arbitrary external `.pkl`/`.joblib` upload/import remains strictly prohibited. Public unauthenticated serving remains out of scope until Milestone 15.

## Consequences

- Zero new mandatory Python or npm dependencies.
- Full backward compatibility with Milestones 1–12 and all existing API/DB contracts.
- Single source of truth for artifact storage, integrity verification, job execution, and local explanations.
