# Feature Guide: ML Experiment Configuration & Reproducible Data Splitting (`AML-050`)

> **Status:** Implemented & verified locally (Milestone 5 — `AML-050`).  
> **Scope Boundary:** Prepares validated, leakage-safe ML experiment configurations, reproducible dataset splits, and immutable snapshots. Actual multi-model training executes in Milestone 6 (no fake `/train` endpoint or simulated training progress exists).

---

## 1. Capabilities

1. **Problem Type Recommendations (`POST /api/datasets/{dataset_id}/ml/problem-recommendation`):**
   - Inspects target column type, cardinality, distribution, and missingness to recommend `binary_classification`, `multiclass_classification`, or `regression` with supporting evidence, alternative interpretations (e.g., integer targets that may be discrete classes or counts), and explicit user confirmation.
   - Clearly documents unsupported tasks (`multilabel_classification`, `multi_output_regression`, `clustering`, `time_series_forecasting`, `anomaly_detection`).
2. **Target & Feature Selection Validation:**
   - Protects the target column from feature preprocessing and input feature lists.
   - Never silently imputes missing targets (`missing_target_policy`: `error` or explicit `drop_rows` with row-level audit trail).
   - Detects identifier-like, constant, entirely missing, high-cardinality, and target-duplicating features with clear warnings.
3. **Leakage-Safe Data Preparation Boundaries (`preparation_boundaries.py`):**
   - **Pre-split (non-learning only):** stable 0-based row ID assignment, explicit missing-target/group/timestamp eligibility checks, and duplicate warnings.
   - **Post-split (training partition only):** Stage A row-level operations and Stage B/C learned preprocessing transformers (`TabularPreprocessor`) fit strictly on training rows; validation/test rows are never refitted or row-dropped.
4. **Reproducible Dataset Splitting (`data_splitter.py`, `split_manifest_store.py`, `split_quality.py`):**
   - Supports 2-way (`train_test`) and 3-way (`train_validation_test`) splits across 4 strategies: `random`, `stratified` (classification only), `group` (zero group overlap), and `chronological` (with optional `temporal_gap` buffer).
   - Persists compact JSON row-index manifests behind `LocalStorageService("reports")` (never duplicating full CSV/XLSX datasets), verified on load by both `dataset_checksum` and `manifest_sha256`.
   - Computes partition integrity diagnostics (row counts, class coverage, group isolation, chronological date ranges) without leaking held-out test statistics into modeling.
5. **Cross-Validation, Task-Aware Metrics, Class Imbalance & Resource Profiles:**
   - **Cross-Validation (7 strategies):** `kfold`, `stratified_kfold`, `repeated_kfold`, `repeated_stratified_kfold`, `group_kfold`, `stratified_group_kfold`, `time_series_split` (runs strictly inside the training partition; held-out test never participates).
   - **Evaluation Metrics (17 metrics):** 10 classification (`accuracy`, `balanced_accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `pr_auc`, `log_loss`, `cohen_kappa`, `matthews_corrcoef`) and 7 regression (`mae`, `mse`, `rmse`, `r2`, `adjusted_r2`, `mape`, `median_absolute_error`).
   - **Class Imbalance (5 config-only strategies):** `none`, `class_weight`, `random_oversampling`, `random_undersampling`, `smote` (applied exclusively inside future Milestone 6 training folds).
   - **Local Resource Profiles:** `fast`, `balanced`, `thorough`, `custom` with honest soft-budget execution disclaimers.
6. **Versioning, Readiness Validation & Immutable Snapshots:**
   - Honest statuses only: `draft`, `invalid`, `ready_for_training`.
   - Immutable snapshots (`experiment_snapshots`) freeze the exact experiment settings, dataset checksum, split reference, and embedded preprocessing configuration snapshot (`snapshot_sha256`) so later edits to drafts or preprocessing configs cannot mutate recorded configurations.

---

## 2. Frontend Routes

- `#/experiments` — Experiment Management Workspace (list, filter by dataset, duplicate, edit, delete with confirmation).
- `#/experiments/new` (optional `?datasetId=<uuid>`) — 10-step Guided ML Setup Wizard with Beginner / Advanced toggle, Save Draft, unsaved-changes guard, interactive partition bars & grouped class distribution chart, task-filtered CV/metrics/imbalance/resource controls, direct section-edit review tiles, readiness validation, and immutable snapshots.
- `#/experiments/<experiment_id>` — Resume editing or reviewing an existing saved experiment.

---

## 3. Architecture & Governance

- Architecture Decision Record: [ADR-007](../decisions/ADR-007-ml-experiment-and-splitting-architecture.md)
- Database Migration: `backend/alembic/versions/0003_create_experiments_and_splits_tables.py` (`experiments`, `dataset_splits`, `experiment_snapshots`)
- Pure ML modules (`backend/app/ml_engine/experiments/`): zero FastAPI/SQLAlchemy/pickle/eval imports (enforced by static AST test).
