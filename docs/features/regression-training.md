# Feature Guide: Regression Training Engine (`AML-070`)

> **Status:** Implemented & verified on `main` (Milestone 7 — `AML-070`).  
> **Scope Boundary:** Extends OpenAutoML's shared supervised learning engine (`backend/app/ml_engine/training/`) to support end-to-end tabular **regression** training alongside Milestone 6 classification—with leakage-safe preprocessing, optional numerical target transformations, 10 regression metrics, `DummyRegressor` baselines, non-stratified cross-validation, basic validation residual diagnostics, development-only refit artifacts, and full regression UIs. Hyperparameter search (GridSearch/Randomized/Bayesian HPO), comprehensive held-out final test evaluation, SHAP explainability, external model import/export, and deployment inference remain intentionally deferred to Milestone 8+.

---

## 1. Supported Regression Algorithms

Served authoritatively from `GET /api/ml/regression/models` (`backend/app/ml_engine/training/regression/models.py`) and registered in the shared `DEFAULT_MODEL_REGISTRY`:

- **14 Core scikit-learn Regressors (always available):**
  - `dummy_regressor` (Baseline: `mean`, `median`, `quantile`, `constant`)
  - Linear / Regularized / Robust: `linear_regression`, `ridge_regressor`, `lasso_regressor`, `elastic_net_regressor`, `huber_regressor`
  - Distance & Kernel: `knn_regressor`, `svr`
  - Tree & Ensembles: `decision_tree_regressor`, `random_forest_regressor`, `extra_trees_regressor`, `adaboost_regressor`, `gradient_boosting_regressor`, `hist_gradient_boosting_regressor`
- **3 Optional Regressors (gracefully checked via runtime availability):**
  - `xgb_regressor` (`xgboost`), `lgbm_regressor` (`lightgbm`), `catboost_regressor` (`catboost`) — surfaced as unavailable with a clear dependency note when uninstalled; all 14 core regressors remain available without them.
- **Transparent Profiles:** `fast`, `balanced`, `thorough`, `custom` (explicitly no hidden hyperparameter optimization).

---

## 2. Numerical Target Handling, Leakage-Safe Pipelines & Optional Target Transforms

For every cross-validation fold and holdout validation split:
1. **Numerical Target Validation (`regression/target.py`):** Preserves continuous `float64` targets without class label encoding or silent target binning. Rejects non-numeric, boolean, NaN/Inf, or constant training targets with clear diagnostics.
2. **Leakage-Safe Preprocessing (`regression/pipeline.py`):** Reuses Milestone 4's `TabularPreprocessor` plus recorded compatibility adapters (`SimpleImputer`, `OneHotEncoder(handle_unknown="ignore")`, `StandardScaler`, dense cell safety cap) strictly inside training folds. Rejects class-imbalance resampling (`imbalance.strategy != "none"`) on regression experiments.
3. **Optional Target Transformations (`regression/target_transforms.py`):** Supports `none`, `log`, `log1p`, `standard_scale`, `yeo_johnson`, and `box_cox` via scikit-learn `TransformedTargetRegressor` fitted strictly on training targets only. Domain constraints (`y > 0` for `log`/`box_cox`, `y >= 0` for `log1p`) are strictly validated without silent shifting; validation predictions and all metrics are automatically inverted back to original target units.
4. **Shared Cross-Validation (`cross_validation.py`):** Supports `kfold`, `repeated_kfold`, `group_kfold`, and `time_series_split` strictly within `train_indices` (never touching `test_indices`). Explicitly blocks stratified CV strategies (`stratified_kfold`, `repeated_stratified_kfold`, `stratified_group_kfold`) on continuous regression targets without silent binning.

---

## 3. Regression Metrics & Validation Residual Diagnostics

- **10 Hand-Verified Metrics (`regression/metrics.py` & `experiments/metrics_registry.py`):**
  - Error metrics (lower is better, `minimize`): `mae`, `mse`, `rmse`, `median_ae`, `mape`, `smape`, `msle`, `rmsle`
  - Goodness-of-fit metrics (higher is better, `maximize`): `r2`, `explained_variance`
  - Negative $R^2$ is preserved visibly (never clipped to 0 and never labeled as "% accuracy"). Undefined metrics (e.g. `mape` when actuals contain 0, `msle`/`rmsle` when actuals or predictions are negative) return explicit `None` with clear explanations instead of silent clipping or NaN.
- **Basic Validation Residual Diagnostics (`regression/diagnostics.py`):**
  - Computes residual summaries (`actual - predicted`), Actual vs. Predicted scatter data (with $y = x$ reference line), Residual vs. Predicted scatter data (with $y = 0$ reference line), and Residual Distribution histogram strictly from CV out-of-fold or validation-partition predictions.
  - Deterministically caps scatter payloads (`<= 500` points) with explicit sampling disclosure, averages repeated-CV predictions per unique observation so repeated rows are never treated as independent points, and discloses that plots do not imply causality.

---

## 4. Shared Persistence, Background Execution & Artifacts

- **Zero Breaking DB Migration:** Reuses Alembic migration `0004` tables (`training_runs`, `training_candidates`, `training_artifacts`) for both classification and regression runs; adds optional `problem_type` and `status` filtering on `GET /api/training/runs`.
- **Isolated Subprocess Worker & Teardown Hardening:** `training_worker.py` dispatches both classification and regression runs through `execute_training_run()` and `rank_candidates()`; `TrainingJobManager` reaps exiting terminal processes cleanly before enforcing concurrency limits.
- **Trusted Internal Model Artifacts (`TrainingArtifactStore`):** Persists refitted development regression pipelines (fitted preprocessor + optional `TransformedTargetRegressor` + regressor + `target_metadata` + library versions) inside `LocalStorageService("models")` with SHA-256 verification before any `joblib.load()`. Held-out test rows remain untouched.

---

## 5. Frontend Workspaces

- `#/training/new` (optional `?experimentId=<uuid>`) — Task-aware Model Selection (`ModelSelectionPage`) auto-detecting classification vs. regression experiments, loading `/api/ml/regression/models`, exposing `DummyRegressor` strategies (`mean`, `median`, `quantile`, `constant`) and optional target transformations.
- `#/training/<run_id>` — Live Training Monitor (`TrainingRunMonitorPage`) dispatching to `RegressionResultsPanel` (sortable comparison table across RMSE/MAE/MSE/R²/Median AE/MAPE/SMAPE with visible negative $R^2$ and optimization direction indicators, `BarHistogramChart` comparisons, refit & artifact history) and `RegressionDiagnosticsCharts` (Actual vs. Predicted SVG, Residual vs. Predicted SVG, Residual Distribution histogram).
- `#/training` — Unified Supervised Training History (`TrainingHistoryPage`) with Problem Type and Status filters plus explicit non-comparability warnings when mixed problem types or incompatible splits are visible.

---

## 6. Architecture Decision Record

- See [ADR-009: Task-Aware Regression Training Architecture](../decisions/ADR-009-task-aware-regression-training-architecture.md).
