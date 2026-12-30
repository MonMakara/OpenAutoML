# Feature Guide: Classification Training Engine (`AML-060`)

> **Status:** Implemented & verified on `main` (Milestone 6 — `AML-060`).  
> **Scope Boundary:** Supports binary and multiclass tabular classification training with leakage-safe preprocessing, cross-validation, background execution, candidate comparison, and trusted internal refit artifacts. Regression training is implemented in Milestone 7 ([regression-training.md](regression-training.md)); hyperparameter search, comprehensive final held-out test evaluation, and external model export/prediction remain deferred to Milestone 8+.

---

## 1. Supported Classification Algorithms

Served authoritatively from `GET /api/ml/classification/models` (`backend/app/ml_engine/training/classification/models.py`):

- **11 Core scikit-learn Classifiers (always available):**
  - `dummy_classifier` (Baseline: `most_frequent`, `prior`, `stratified`, `uniform`)
  - `logistic_regression`, `knn_classifier`, `gaussian_nb`, `decision_tree_classifier`, `random_forest_classifier`, `extra_trees_classifier`, `svc`, `adaboost_classifier`, `gradient_boosting_classifier`, `hist_gradient_boosting_classifier`
- **3 Optional Classifiers (gracefully checked via runtime availability):**
  - `xgb_classifier` (`xgboost`), `lgbm_classifier` (`lightgbm`), `catboost_classifier` (`catboost`) — surfaced as unavailable with a clear dependency note when uninstalled; core classification runs without them.
- **Transparent Profiles:** `fast`, `balanced`, `thorough`, `custom` (with optional `DummyClassifier` baseline inclusion).

---

## 2. Leakage-Safe Training Pipeline & Resampling

For every CV fold and holdout validation split:
1. Resolve training and validation indices strictly from the SHA-256-verified `SplitManifestStore` (held-out test indices never participate in CV or candidate ranking).
2. Fit a fresh Milestone 4 `TabularPreprocessor` (Stage A training-only row operations + Stage B/C learned transformers) and any recorded model-compatibility adapter (`SimpleImputer`, `OneHotEncoder(handle_unknown="ignore")`, `StandardScaler`, sparse/dense safety cap) strictly on training data.
3. Apply training-only class imbalance treatment (`none`, `class_weight`, `random_oversampling`, `random_undersampling`, or pure-NumPy/NearestNeighbors `smote` for strictly numeric finite matrices) strictly inside training folds—never on validation or test partitions.
4. Fit a fresh allowlisted estimator from `classification/factory.py` (never instantiating arbitrary user class paths), evaluate validation predictions using exact `TargetLabelManager` class alignment, and report undefined metrics explicitly rather than fabricating values.

---

## 3. Background Execution, Recovery & Internal Artifacts

- **Isolated Subprocess Worker:** `TrainingJobManager` (`backend/app/services/training_executor.py`) launches `python -m app.services.training_worker` with `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` / `MKL_NUM_THREADS=1`, bounded concurrency (`MAX_CONCURRENT_TRAINING_RUNS = 1`), cooperative + signal-escalated cancellation (`cancelling` -> `cancelled` only after execution stops), and startup interrupted-run recovery (`interrupted`).
- **Database Persistence (Migration `0004`):** `training_runs`, `training_candidates`, and `training_artifacts`.
- **Trusted Internal Model Artifacts (`ClassificationArtifactStore`):** Persists refitted development pipelines (fitted preprocessor + label manager + fitted classifier + feature schema + library versions) inside `LocalStorageService("models")` with SHA-256 verification before any `joblib.load()`. Never accepts user-uploaded `.pkl`/`.joblib` files.

---

## 4. Frontend Routes

- `#/training/new` (optional `?experimentId=<uuid>`) — Classification Model Selection (Beginner & Advanced modes powered by `/api/ml/classification/models`).
- `#/training/<run_id>` — Live Training Monitoring Dashboard (real polling stopping on terminal status, genuine stage/model/fold/elapsed counters, safe cancel) + Classification Results Workspace (sortable validation comparison table, `BarHistogramChart` comparison & per-fold charts, candidate details, refit & artifact creation).
- `#/training` — Paginated Training Run History with split-compatibility warnings and one-click reuse into a new run.

---

## 5. Architecture & Shared Regression Integration

- ADRs: [ADR-008](../decisions/ADR-008-classification-training-architecture.md) · [ADR-009](../decisions/ADR-009-task-aware-regression-training-architecture.md)
- Milestone 7 ([regression-training.md](regression-training.md)) reuses `ModelRegistry`, `TrainingRunConfig`, `TrainingRun`/`TrainingCandidate`/`TrainingArtifact`, `TrainingJobManager`, and `TrainingArtifactStore` via the sibling `regression/` package under `backend/app/ml_engine/training/`.
