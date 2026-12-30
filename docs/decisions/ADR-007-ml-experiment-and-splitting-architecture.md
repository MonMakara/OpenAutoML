# ADR-007: ML Experiment Configuration & Reproducible Data Splitting Architecture

- **Status:** Accepted
- **Date:** 2026-12-30
- **Task:** `AML-050` (Milestone 5)

---

## Context

OpenAutoML needs a statistically sound, leakage-safe ML experiment configuration and reproducible dataset splitting system that prepares tabular datasets for future model training (Milestone 6) without introducing premature training execution or distributed infrastructure.

---

## Decision

### 1. Five Strictly Distinct Lifecycle Entities
1. **Editable Draft Experiment Configuration (`experiments`):** User-editable ML problem setup (dataset, target, confirmed problem type, selected features, preprocessing config reference, split strategy, CV strategy, metrics, imbalance settings, resource limits) with status strictly in `draft`, `invalid`, or `ready_for_training` (never fake `training` or `completed` states).
2. **Immutable Experiment Configuration Snapshot (`experiment_snapshots`):** Frozen point-in-time record embedding both the complete experiment config AND an immutable copy of the referenced preprocessing configuration so later edits to preprocessing or draft experiments cannot alter historical reproducibility.
3. **Reproducible Dataset Split Manifest (`dataset_splits` + `LocalStorageService("reports")`):** Stores deterministic partition row-index arrays (`train`, `validation`, `test`, `excluded` with reasons) as a checksum-verified JSON manifest behind `LocalStorageService` rather than duplicating full CSV/XLSX datasets or bloating SQLite rows. Always validates `dataset_checksum` before reuse.
4. **Future Training Run (Milestone 6+):** Separate execution record referencing an immutable snapshot and split manifest.
5. **Future Trained Model Artifact (Milestone 6+):** Versioned, SHA-256-verified artifact produced by a training run.

### 2. Leakage-Safe Data Preparation Boundaries
- **Before splitting:** Only non-learning dataset eligibility operations run (schema validation, explicit missing/invalid target row exclusion with recorded indices/reasons, stable row ID tracking).
- **After splitting (Training partitions / CV folds only):** All learned preprocessing (`TabularPreprocessor.fit`), statistical feature selection, outlier clipping thresholds, and class resampling execute exclusively inside training partitions and independently inside every cross-validation training fold.
- **Validation & Test partitions:** Transformed strictly with training-fitted pipelines; difficult rows are never silently removed; held-out test partitions never participate in cross-validation or automated configuration selection.

### 3. Dependencies & Modularity
- **Zero new dependencies:** Reuses `scikit-learn 1.10.0` (`KFold`, `StratifiedKFold`, `RepeatedKFold`, `RepeatedStratifiedKFold`, `GroupKFold`, `StratifiedGroupKFold`, `GroupShuffleSplit`, `TimeSeriesSplit`, `train_test_split`), `pandas`, `numpy`, `SQLAlchemy 2.x`, `Alembic`, and `LocalStorageService`.
- All pure ML logic resides under `backend/app/ml_engine/experiments/` and never imports FastAPI, Starlette, or SQLAlchemy.
