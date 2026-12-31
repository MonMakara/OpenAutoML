# ADR-015: Experiment Lifecycle, Model Registry, and Reproducibility Architecture

- **Status:** Accepted
- **Date:** 2026-12-31
- **Task:** `AML-120` (Milestone 12 — Step 1)

---

## Context

Through Milestones 1–11, OpenAutoML established strong building blocks across the tabular ML lifecycle:

- **Datasets:** `Dataset` ORM model with `storage_key` and `sha256_checksum` behind `LocalStorageService("datasets")`.
- **Preprocessing & Experiments:** `PreprocessingConfiguration` (versioned), `Experiment` (versioned editable config), `DatasetSplit` (`SplitManifestStore` SHA-256 JSON manifests), and immutable `ExperimentSnapshot`.
- **Execution & Artifacts:** `TrainingRun`/`TrainingCandidate`/`TrainingArtifact`, `OptimizationRun`/`OptimizationTrial`/`OptimizationArtifact` (verified by SHA-256 in `TrainingArtifactStore`), `ModelEvaluation` (immutable held-out test records), `ExplainabilityRun`, and Milestone 11 `UnifiedJobRuntime` (`background_jobs`, `job_attempts`, `job_events`).

However, several lifecycle and reproducibility gaps remain:
1. Datasets have no explicit immutable version sequence (`v1`, `v2`, ...) or schema comparison across revisions.
2. Experiments lack archival, pinning, notes, tags, cross-stage activity timelines, and structured configuration version diffs.
3. Fitted model artifacts exist inside training/optimization tables, but there is no centralized Model Registry (`RegisteredModel` -> immutable `ModelVersion` -> mutable preferred alias), lifecycle governance (`candidate`/`validated`/`preferred`/`archived`), or structured Model Cards.
4. Provenance links exist across tables, but there is no unified forward/backward artifact lineage tracer or execution environment snapshot capture.
5. There is no portable versioned reproduction manifest, controlled rerun engine with tolerance-based verification, or safe JSON experiment import/export with reference-aware deletion guards.

## Decision

Introduce a pure, web-agnostic **`backend/app/lifecycle/`** domain package and additive SQLAlchemy/Alembic persistence (**Migration `0009_create_lifecycle_and_registry_tables`**) that **organizes and extends** existing M1–M11 entities without duplicating raw datasets, model `.joblib` binaries, or worker execution infrastructure:

1. **Reuse Existing Stores:**
   - Immutable dataset versions store raw files via existing `LocalStorageService("datasets")`; existing `Dataset` rows remain compatible as implicit Version 1.
   - `ModelVersion` records reference existing `TrainingArtifact` or `OptimizationArtifact` IDs and SHA-256 checksums without duplicating serialized pipeline binaries.
   - Controlled experiment reproductions execute through Milestone 11's `UnifiedJobRuntime` and preserve original reference runs and Milestone 9 held-out immutability.
2. **Strict Separation of Concepts:**
   - `Experiment` (editable metadata + lifecycle state) ≠ `ExperimentSnapshot` / `ConfigurationVersion` (immutable config) ≠ `TrainingRun`/`OptimizationRun` (execution) ≠ `ModelEvaluation` (immutable test/dev evidence) ≠ `ExplainabilityRun` ≠ `RegisteredModel`/`ModelVersion` ≠ `BackgroundJob`.
3. **Pure Layer Boundary:**
   - `backend/app/lifecycle/` must NEVER import `fastapi`, `starlette`, `pickle`, or execute untrusted code/commands.
4. **Honest Reproducibility & Provenance:**
   - Environment snapshots capture real runtime versions without leaking secrets or private absolute paths; missing historical metadata is reported as unavailable, never fabricated.
   - Reproduction verification uses explicit configurable tolerances and discloses hardware/library/parallelism nondeterminism honestly.
   - Lifecycle states (`candidate`/`validated`/`preferred`/`archived`) never claim automatic production deployment approval, and held-out test evaluations are never auto-triggered during reproduction or model selection.
5. **Zero New Mandatory Dependencies:**
   - No MLflow, external tracking servers, cloud registries, or new mandatory Python/npm packages.

## Consequences

- **Positive:** Full end-to-end traceability, model governance, and reproducibility on any local workstation with 100% backward compatibility for Milestones 1–11 records and APIs.
- **Trade-offs:** Local single-user trust model remains; external model binary export (ONNX/portable serving) and prediction serving remain cleanly deferred to Milestone 13+.
