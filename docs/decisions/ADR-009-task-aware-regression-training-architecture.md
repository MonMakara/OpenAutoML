# ADR-009: Task-Aware Supervised Learning Architecture (Classification + Regression)

- **Status:** Accepted (Milestone 7 — `AML-070`)
- **Date:** 2026-12-30

---

## 1. Audit of Milestone 6 Infrastructure

Inspecting Milestone 6 (`AML-060`) confirmed:
- **Directly reusable without schema rewrite:**
  - `training_runs`, `training_candidates`, `training_artifacts` SQLite tables (Migration `0004`) already store `problem_type`, `primary_metric`, `metrics_json`, `fold_results_json`, `run_config_json`, and `metadata_json` without classification-only constraints.
  - `SQLAlchemyTrainingRepository` and `TrainingJobManager` (`training_executor.py`) are task-agnostic; adding optional `problem_type` and `status` filters on `list_runs()` requires zero schema migration.
  - `ModelRegistry` (`registry.py`) already partitions algorithms by `task_family` (`"classification"` | `"regression"`).
- **Classification-specific assumptions to generalize cleanly:**
  1. Single authoritative registry: unify classification and regression `ModelSpec` entries under one shared `DEFAULT_MODEL_REGISTRY` while preserving `task_family` filtering so classifiers can never be chosen for regression and vice versa.
  2. Shared model factory (`backend/app/ml_engine/training/factory.py`): centralize task-type dispatch, deterministic seeding, nested-parallelism capping, and allowlisted builders for both classifiers and regressors (keeping `classification/factory.py` as a backward-compatible façade).
  3. Task-aware target handling: regression strictly skips `TargetLabelManager` and class-imbalance resampling, using `NumericalTargetValidator` + optional `TransformedTargetRegressor` wrapper fitted strictly on training targets so all predictions and metrics are reported in original target units.
  4. Shared execution, persistence, artifacts & UI: `training_worker.py`, `TrainingService`, `TrainingArtifactStore`, `ModelSelectionPage`, `TrainingRunMonitorPage`, `TrainingResultsPanel`, and `TrainingHistoryPage` automatically adapt to `problem_type` (`binary_classification`, `multiclass_classification`, `regression`).

---

## 2. Structural Invariants

- **No competing system:** Both classification and regression share `/api/training/runs/*`, `TrainingJobManager`, SQLite persistence, and `LocalStorageService("models")`.
- **Zero M6 regression:** All existing classification endpoints, schemas, and tests remain 100% backward compatible.
- **No silent mutations:** Regression rejects incompatible class-imbalance settings (`imbalance.strategy != "none"`) and rejects invalid log/Box-Cox target domains rather than silently shifting target values or switching settings.
