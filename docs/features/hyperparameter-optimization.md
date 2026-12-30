# Hyperparameter Optimization & Automated Tuning (Milestone 8 / `AML-080`)

OpenAutoML extends its shared Classification & Regression training engine (`backend/app/ml_engine/training/`) with a pure, leakage-safe **Automated Hyperparameter Optimization** layer (`backend/app/ml_engine/optimization/`).

---

## 1. Supported Optimization Methods

| Method | Identifier | Dependency | Behavior |
| --- | --- | --- | --- |
| **Grid Search** | `grid_search` | Core (zero extra deps) | Deterministic, conditional-aware exhaustive enumeration over finite grids with exact pre-flight combination counting and hard cap enforcement (`max_grid_combinations <= 500`). |
| **Random Search** | `random_search` | Core (zero extra deps) | Reproducible seeded NumPy `PCG64` sampling across linear, logarithmic, discrete, and categorical distributions with conditional parameter resolution and deduplication. |
| **Bayesian Optimization (Optuna TPE)** | `optuna_tpe` | Optional (`optuna`) | Tree-structured Parzen Estimator executed strictly in-memory inside the isolated worker while OpenAutoML's SQLite database remains the single authoritative state store. Gracefully disabled with a clear dependency note when `optuna` is not installed. |

---

## 2. Validated Search Space Registry

- Covers all **10 core classifiers**, **13 core regressors**, and **6 availability-gated optional boosters** (`xgboost`, `lightgbm`, `catboost` for classification and regression).
- Every tunable hyperparameter is allowlisted against `DEFAULT_MODEL_REGISTRY`, with explicit ranges, distributions (`linear`, `log`, `categorical`, `discrete`), finite `grid_values`, defaults, and conditional activation rules (for example, `svc`/`svr` `gamma` is active only when `kernel in ["rbf", "poly", "sigmoid"]`).
- Unknown parameters, invalid distributions, out-of-bounds values, non-finite floats (`NaN`/`Inf`), and cross-task algorithms are rejected before execution.

---

## 3. Leakage Prevention, Early Stopping & Pruning

- **Held-Out Test Isolation:** Held-out `test_indices` are never accessed during search, cross-validation, early stopping, pruning, ranking, or development-only refit.
- **Per-Fold Fitting:** Preprocessing (`TabularPreprocessor`), classification class-imbalance resampling, and regression target transformations (`log1p`, `yeo_johnson`, etc.) are fitted strictly on each training fold.
- **Safe Estimator Early Stopping:** Optional early stopping for boosting estimators (`HistGradientBoosting*`, `GradientBoosting*`) splits an inner validation subset strictly from the *training fold* (never the CV validation fold or held-out test set) and automatically disables on `group` splits, `chronological` splits, or folds with `< 40` rows.
- **Genuine Fold-Step Pruning:** Optional `FoldStepPruner` (`median` or `percentile`) compares running per-fold validation means at identical fold depths after configurable warmup (`min_completed_trials`, `min_steps`), respects metric direction (`maximize` vs. `minimize`), marks pruned trials ineligible for ranking, and automatically disables on non-CV splits and `time_series_split`.
- **Immutable Fold Cache:** `prepare_optimization_context()` materializes immutable per-fold `(X_train, y_train, X_val, y_val)` slices once per optimization run to avoid redundant slicing and target validation across trials.

---

## 4. Profiles, Resource Budgets & Ranking

- **Profiles:** `fast`, `balanced`, `thorough`, and `custom` presets adjust candidate models and trial/duration budgets while strictly preserving the experiment's locked cross-validation split.
- **Hard System Caps:** `max_trials <= 500`, `max_trials_per_model <= 200`, `max_grid_combinations <= 500`, `max_duration_seconds <= 7200`, `max_models <= 10`, `max_cpu_workers <= 8`.
- **Direction-Aware Ranking & Governance:** Higher-is-better classification/regression metrics (`f1`, `accuracy`, `roc_auc`, `r2`, etc.) maximize; lower-is-better error metrics (`rmse`, `mae`, `log_loss`, etc.) minimize. Baseline, failed, pruned, and non-finite trials are excluded from ranking.
- **Selection-Bias Disclosure:** Every optimization result includes explicit `selection_bias_note` and `significance_note` disclosures explaining that CV optimization scores can carry optimistic selection bias and do not substitute for held-out test evaluation (Milestone 9).
- **Non-Causal Parameter Importance:** Computes associative Spearman rank correlation (numeric) and eta-squared (categorical) strictly when a model has at least **6 completed trials**, accompanied by an explicit non-causality disclaimer.

---

## 5. Persistence, Recovery, Refit & Portability

- **Alembic Migration `0005`:** Adds `optimization_runs`, `optimization_trials`, and `optimization_artifacts` tables in SQLite.
- **Isolated Background Execution & Continuation Resume:** Runs execute inside an isolated subprocess worker (`optimization_worker.py` managed by `OptimizationJobManager`) with bounded concurrency, cooperative/SIGTERM cancellation, startup interrupted-run recovery, and continuation resume (`POST /api/optimization/runs/{run_id}/resume`) that preserves completed trials and transparently records `resumed_count` and `resume_note`.
- **Development-Only Refit:** `POST /api/optimization/runs/{run_id}/refit` refits an eligible trial strictly on `train` (or optionally `train + validation`) using `TrainingArtifactStore` with SHA-256 integrity verification prior to any deserialization. Individual trials never store `.joblib` binaries.
- **Portability & Exports:** JSON and formula-injection-neutralized CSV exports (`GET /api/optimization/runs/{run_id}/export?format=json|csv`) plus strict backend JSON configuration validation (`POST /api/optimization/configs/validate-import`) with zero code execution.

---

## 6. REST API Endpoints (14 Endpoints)

- `GET /api/ml/optimization/methods`
- `GET /api/ml/models/{model_id}/search-space`
- `POST /api/optimization/runs`
- `GET /api/optimization/runs`
- `GET /api/optimization/runs/{run_id}`
- `GET /api/optimization/runs/{run_id}/status`
- `GET /api/optimization/runs/{run_id}/trials`
- `GET /api/optimization/runs/{run_id}/trials/{trial_id}`
- `GET /api/optimization/runs/{run_id}/results`
- `POST /api/optimization/runs/{run_id}/cancel`
- `POST /api/optimization/runs/{run_id}/resume`
- `POST /api/optimization/runs/{run_id}/refit`
- `GET /api/optimization/runs/{run_id}/export`
- `POST /api/optimization/configs/validate-import`

---

## 7. Frontend Routes & Capabilities

- `#/optimization/new` (`OptimizationSetupPage` + `SearchSpaceEditor`): Standard Training vs. Automated Optimization toggle, task-aware algorithm/method/profile selection, live conditional-aware Grid Search combination counter, budget/safeguard controls, and validated JSON config import.
- `#/optimization/<run_id>` (`OptimizationMonitorPage` + `OptimizationResultsPanel` + `OptimizationChartsPanel`): Live polling dashboard (no fabricated ETA), Cancel & Resume controls, governance banners, Default vs. Optimized vs. Baseline comparison, sortable/filterable/paginated Trial Leaderboard, Trial Detail Inspector, 6 zero-dependency accessible SVG visualizations, Refit & Saved Artifacts table, and JSON/CSV/Reuse actions.
- `#/optimization` (`OptimizationHistoryPage`): Filterable history by problem type, method, and status with mixed-task/mixed-split comparability warnings.

---

## 8. Out-of-Scope Boundaries (Deferred to Milestones 9+)

- Comprehensive held-out final test set evaluation & explainability (SHAP/permutation importance)
- Automated stacking/ensembling, neural architecture search, deep learning, or distributed clusters
- External model download (`GET /api/models/{id}/download`) and prediction serving (`POST /api/models/{id}/predict`)
