# Milestone 7 Progress Tracker (`AML-070`)

- **Milestone ID:** M7
- **Task ID:** AML-070 — Regression Training Engine
- **Current Branch:** `feature/aml-070-regression-training`
- **Base Commit:** `766ce38` (`feature/aml-060-classification-training`, 237 backend tests + 38 frontend tests verified)
- **Status Legend:** `Pending` | `In Progress` | `Completed` | `Blocked`

---

## Implementation Steps

| Step | Title | Status | Commit | Validation Summary |
| --- | --- | --- | --- | --- |
| 1 | Existing training architecture audit & task-aware supervised architecture | Completed | `6122357` | ADR-009, task helpers in `common.py`, `regression/` package, M7 tracker |
| 2 | Regression algorithm registry (14 core + 3 optional regressors) | Completed | `f70d810` | `regression/models.py` unified into shared `DEFAULT_MODEL_REGISTRY`; tests passed |
| 3 | Regression model configuration & parameter validation | Completed | `ccdcae3` | `configuration.py` (regressors, baselines, `TargetTransformConfig`) passed |
| 4 | Shared task-aware model factory (classification + regression) | Completed | `227bf68` | `factory.py` fits all 14 core regressors + 11 core classifiers + cross-task guard |
| 5 | Numerical target validation | Completed | `3f259e4` | `regression/target.py` (units, range, zero/neg/const/non-finite guards) passed |
| 6 | Leakage-safe regression pipeline integration | Completed | `2ed3793` | `regression/pipeline.py` (M4 prep, unseen cats, imbalance guard) passed |
| 7 | Optional numerical target transformations | Completed | `91b4fae` | `regression/target_transforms.py` (6 methods, inverse units, domain guard) passed |
| 8 | Regression metrics engine (10 metrics + conventions) | Completed | `ab5210f` | `metrics_registry.py` (+smape/msle/rmsle) + `regression/metrics.py` verified |
| 9 | Regression baseline models (`DummyRegressor`) | Completed | `97d4d44` | `regression/baseline.py` (mean/median/quantile/constant) passed |
| 10 | Regression training service | Completed | `6c61989` | `regression/trainer.py` (log1p original units + graceful domain failure) passed |
| 11 | Shared cross-validation extended for regression | Completed | `2f09ed1` | `cross_validation.py` (KFold, RepeatedKFold, GroupKFold, TimeSeriesSplit, stratified guard) |
| 12 | Multi-model regression profiles & runner | Completed | `968e367` | `runner.py` (`execute_regression_training_run`, `execute_training_run` dispatcher, profiles) |
| 13 | Direction-aware candidate ranking & development-only refit | Completed | `edd24ab` | `comparison.py` (`rank_candidates`, `refit_selected_regression_candidate`, zero test leakage) |
| 14 | Basic validation residual diagnostics & chart payloads | Completed | `aaeb807` | `regression/diagnostics.py` (actual vs pred, residuals, histogram, repeated-CV dedup, sampling) |
| 15 | Training persistence & artifact integration for regression | Completed | `c33aaad` | `training_repository.py` (filters) + `training_artifact_store.py` (regression bundles + SHA-256) |
| 16 | Shared background execution integration (mixed cls + reg) | Completed | `c700679` | `training_worker.py` (shared dispatch, diagnostics persisted, mixed cls+reg subprocess verified) |
| 17 | Task-aware training API + `GET /api/ml/regression/models` | Completed | `a93de5d` | `training.py`, `training_service.py`, `schemas/training.py` (regression catalog, submit, filters, diagnostics, refit) |
| 18 | Frontend task-aware model selection (classification + regression) | Completed | `dc736e0` | `trainingApi.js`, `ModelSelectionPage.jsx`, `DashboardPage.jsx` (regression models, baselines, target transforms) |
| 19 | Frontend regression results dashboard | Completed | `4740e90` | `RegressionResultsPanel.jsx` + `TrainingRunMonitorPage.jsx` dispatch (RMSE/MAE/MSE/visible negative R², refit) |
| 20 | Frontend regression diagnostic visualizations | Completed | `d7800d3` | `RegressionDiagnosticsCharts.jsx` (Actual vs Pred, Residual vs Pred, Histogram, sampling & repeat-CV disclosure) |
| 21 | Unified classification & regression training history | Completed | `a79719e` | `TrainingHistoryPage.jsx` (problem type & status filters, mixed-task non-comparability warning) |
| 22 | Performance & resource management audit + regression benchmarks | Completed | `d7c8b00` | `test_ml_regression_performance.py` (500-row fast + 2,000-row balanced + bounded 500-pt diagnostics + RF artifact) |
| 23 | Security audit & regression security tests | Completed | `9ee15b5` | `test_ml_regression_security.py` + `app/main.py` non-finite 422 JSON sanitizer |
| 24 | ML reliability, leakage & numerical correctness audit | Completed | `720e658` | `test_ml_regression_reliability_audit.py` (test invariance, original units, exact edge cases, group/TS, cls compat) |
| 25 | Complete backend & frontend quality gates | Completed | `cbb4528` | 278 backend tests + 43 frontend tests + Ruff + ESLint + Vite build + `pip check` + 0 new deps |
| 26 | End-to-end verification (regression + classification backward compat) | Completed | `cbb4528` | `test_ml_regression_e2e.py` (upload -> prep -> exp -> split -> train -> diagnostics -> refit -> restart -> SHA-256 unchanged) |
| 27 | Documentation & Milestone 7 final report | Completed | _in this commit_ | `docs/features/regression-training.md`, `README.md`, `CHANGELOG.md`, architecture/security/milestone docs |

---

## Known Blockers
- None. Note: Optional third-party libraries (`xgboost`, `lightgbm`, `catboost`) remain uninstalled in the base Python 3.14.4 environment; all 14 core scikit-learn regressors are fully available and optional regressors degrade gracefully with clear availability metadata.

## Important Architecture Decisions
- **ADR-009:** Reuse `training_runs`, `training_candidates`, `training_artifacts`, `TrainingJobManager`, `TrainingArtifactStore`, `ModelRegistry`, and REST `/api/training/runs/*` endpoints across both classification and regression without duplicating infrastructure or breaking M6 contracts.

## Next Implementation Action
- **Milestone 7 (`AML-070`) Complete — Ready for Human Review & Merge Authorization.** Do not push, merge, or start Milestone 8 without explicit developer authorization.
