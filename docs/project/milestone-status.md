# Verified Milestone Status

This document records **only verified implementation state**—never planned features.

---

## Milestone 1 & 1.1 — Foundation, Hardening & Governance (Verified on `main`)

- FastAPI app factory, health endpoints (`GET /`, `GET /api/health`), environment-driven `Settings`, `.env.example`, structured logging, restrictive CORS, generic HTTP 500 redaction — **Verified on `main`**
- Hardened CSV/XLSX loader & basic analyzer — **Verified on `main`**
- AI governance (`AGENTS.md`, `backend/AGENTS.md`, `frontend/AGENTS.md`), step-based commit policy, GitHub templates & CI workflow — **Verified on `main`**

## Milestone 2 (`AML-020`, `AML-021`, `AML-022`) — Database, Storage & Dataset Management (Verified on `main`)

- **2A (`AML-020`):** SQLAlchemy 2.x `DatabaseManager` (SQLite WAL/FK/busy_timeout), Alembic migration `0001_create_datasets_table`, `Dataset` ORM model, `DatasetRepository`, hardened `LocalStorageService`, shared Pydantic contracts, `DatasetAccessService`, and independent router boundaries — **Verified on `main`**
- **2B (`AML-021`):** `POST /api/datasets/upload`, `GET /api/datasets`, `GET /api/datasets/{dataset_id}`, `PATCH /api/datasets/{dataset_id}`, `GET /api/datasets/{dataset_id}/download`, `DELETE /api/datasets/{dataset_id}`, plus frontend `DatasetUploadCard`, `DatasetListCard`, `DatasetManagementSection`, and Vitest setup — **Verified on `main`**
- **2C (`AML-022`) & M2 Audit:** `GET /api/datasets/{dataset_id}/preview` (bounded pagination, strict JSON), `GET /api/datasets/{dataset_id}/analysis` (semantic type inference, quartiles/std, quality indicators, bounded LRU `AnalysisCache`), frontend `DatasetDetailPage` (`#/datasets/<dataset_id>`), bundled synthetic `examples/` datasets, and CI Vitest gate — **Verified on `main`**
- See [dataset-management.md](../features/dataset-management.md) and [dataset-preview-analysis.md](../features/dataset-preview-analysis.md).

## Milestone 3 (`AML-030`) — Exploratory Data Analysis & Interactive Visualization (Verified on `main`)

- Pure read-only EDA package (`backend/app/ml_engine/eda/`), 9 bounded EDA REST endpoints, bounded `EDACache`, JSON & formula-safe CSV exports, and interactive 8-section frontend EDA workspace with custom accessible SVG charts — **Verified on `main`**
- See [exploratory-data-analysis.md](../features/exploratory-data-analysis.md) and [ADR-005](../decisions/ADR-005-eda-architecture-and-charts.md).

## Milestone 4 (`AML-040`) — Data Preprocessing & Feature Engineering (Verified on `main`)

- Pure, leakage-safe preprocessing & feature engineering engine (`backend/app/ml_engine/preprocessing/`): declarative config schemas & validation, missing/duplicate/outlier handling, One-Hot & Ordinal encoding, numerical scalers, domain-validated transformations, column management, bounded feature engineering, reusable 3-stage `TabularPreprocessor`, deterministic recommendations, isolated before-and-after previews, and safe JSON config export/import — **Verified on `main`**
- SQLAlchemy model `PreprocessingConfiguration`, Alembic migration `0002_create_preprocessing_configurations_table` (`ON DELETE CASCADE`), `SQLAlchemyPreprocessingConfigRepository`, 12 Preprocessing REST API endpoints with bounded `PreprocessingCache`, and frontend Preprocessing Workspace (`#/datasets/<dataset_id>/preprocessing`) — **Verified on `main`**
- See [data-preprocessing.md](../features/data-preprocessing.md) and [ADR-006](../decisions/ADR-006-preprocessing-pipeline-architecture.md).

## Milestone 5 (`AML-050`) — ML Problem Configuration & Reproducible Data Splitting (Verified on `main`)

- Pure, leakage-safe ML experiment configuration & splitting package (`backend/app/ml_engine/experiments/`): problem type recommendations, target & feature validation, versioned config & immutable snapshot schemas, pre-/post-split preparation boundaries, 2-way & 3-way random/stratified/group/chronological splitting, split quality diagnostics, 7 CV strategies, 5 config-only class imbalance strategies, 20 task-aware evaluation metrics (extended in M7), local resource profiles, and training-readiness validation — **Verified on `main`**
- SQLAlchemy models (`Experiment`, `DatasetSplit`, `ExperimentSnapshot`), Alembic migration `0003_create_experiments_and_splits_tables`, `SQLAlchemyExperimentRepository`, SHA-256-verified `SplitManifestStore` behind `LocalStorageService("reports")`, 18 ML Experiment & Catalog REST API endpoints, and frontend Experiment Management Workspace & 10-step Guided Setup Wizard (`#/experiments`, `#/experiments/new`, `#/experiments/<id>`) — **Verified on `main`**
- See [ml-experiment-configuration.md](../features/ml-experiment-configuration.md) and [ADR-007](../decisions/ADR-007-ml-experiment-and-splitting-architecture.md).

## Milestone 6 (`AML-060`) — Classification Training Engine (Verified on `main`)

- Pure, framework-agnostic training core & classification specialization (`backend/app/ml_engine/training/`): authoritative registry of 11 core + 3 optional dependency-checked classifiers, strict hyperparameter validation, allowlisted estimator factory, leakage-safe M4-integrated training pipelines, binary/multiclass label management, training-only class imbalance resampling (incl. pure-NumPy/NearestNeighbors SMOTE), hand-verified classification metrics, `DummyClassifier` baselines, shared-fold CV, multi-model runner with transparent profiles, and direction-aware candidate ranking & development-only refit — **Verified on `main`**
- SQLAlchemy models (`TrainingRun`, `TrainingCandidate`, `TrainingArtifact`), Alembic migration `0004_create_training_tables`, `SQLAlchemyTrainingRepository`, isolated local subprocess background execution (`TrainingJobManager`, `training_worker.py`) with safe cancellation & startup recovery, SHA-256-verified internal artifacts, 10 Classification Training REST API endpoints, and frontend training workspaces (`#/training/new`, `#/training/<run_id>`, `#/training`) — **Verified on `main`**
- See [classification-training.md](../features/classification-training.md), [ADR-008](../decisions/ADR-008-classification-training-architecture.md), and [M6_PROGRESS.md](milestones/M6_PROGRESS.md).

## Milestone 7 (`AML-070`) — Regression Training Engine (Verified on `main`)

- Task-aware supervised learning extensions & `regression/` specialization (`backend/app/ml_engine/training/`): 14 core + 3 optional dependency-checked regressors registered in shared `DEFAULT_MODEL_REGISTRY`, validated regressor hyperparameters & `TargetTransformConfig`, unified allowlisted `factory.py`, numerical target validation (`regression/target.py`), leakage-safe `RegressionTrainingPipeline`, optional training-only target transforms (`none`/`log`/`log1p`/`standard_scale`/`yeo_johnson`/`box_cox`), 10 hand-verified regression metrics (20 metrics total in `metrics_registry.py`), `DummyRegressor` baselines, shared non-stratified CV (`kfold`/`repeated_kfold`/`group_kfold`/`time_series_split`), multi-model runner & unified `execute_training_run()` dispatcher, direction-aware `rank_candidates()` & development-only `refit_selected_regression_candidate()`, and bounded validation residual diagnostics (`regression/diagnostics.py`) — **Verified on `main`**
- Zero breaking DB migration (reuses Migration `0004`), optional `problem_type`/`status` filters on `GET /api/training/runs`, `TrainingArtifactStore` SHA-256-verified regression bundles, task-aware `training_worker.py` + `TrainingJobManager` teardown hardening, `GET /api/ml/regression/models`, and non-finite float HTTP 422 JSON sanitizer in `app/main.py` — **Verified on `main`**
- Frontend task-aware `ModelSelectionPage`, `RegressionResultsPanel` (RMSE/MAE/MSE/visible negative R²/Median AE/MAPE/SMAPE), `RegressionDiagnosticsCharts` (Actual vs. Predicted SVG, Residual vs. Predicted SVG, Residual Distribution histogram), and unified filterable `TrainingHistoryPage` — **Verified on `main`**
- Verified test & quality gates on `main`: **278 backend tests**, **43 frontend tests**, Ruff (`check` & `format`), ESLint, Vite production build, `pip check`, zero new Python/npm dependencies, and measured 171.1 ms (`fast`, 500 rows, 4 models) / 468.6 ms (`balanced`, 2,000 rows, 6 models, 500-point capped diagnostics) / 436.1 ms RF refit (~4.04 MB artifact).
- See [regression-training.md](../features/regression-training.md), [ADR-009](../decisions/ADR-009-task-aware-regression-training-architecture.md), and [M7_PROGRESS.md](milestones/M7_PROGRESS.md).

## Milestone 8 (`AML-080`) — Automated Hyperparameter Tuning & Optimization (Verified on `main`)

- Pure, framework-agnostic optimization engine (`backend/app/ml_engine/optimization/`): validated search space registry (10 core classifiers + 13 core regressors + 6 optional boosters, conditional parameter rules), strict configuration schemas, bounded deterministic Grid Search, reproducible seeded Random Search, optional availability-gated Optuna TPE (in-memory worker, single-DB state), shared leakage-safe trial executor with immutable per-run `prepared_folds` cache, safe inner-split estimator early stopping, optional genuine fold-step trial pruning, hard/soft resource budget manager, transparent `fast`/`balanced`/`thorough`/`custom` profiles, direction-aware trial ranking with default/baseline deltas and non-causal Spearman/eta-squared parameter importance (`>= 6` trials), and development-only best configuration refit — **Verified on `main`**
- SQLAlchemy models (`OptimizationRun`, `OptimizationTrial`, `OptimizationArtifact`), Alembic migration `0005_create_optimization_tables`, `SQLAlchemyOptimizationRepository`, isolated local subprocess execution (`OptimizationJobManager`, `optimization_worker.py`) with safe cancellation, startup recovery & continuation resume, `OptimizationService`, and 14 REST API endpoints including formula-safe CSV/JSON exports and validated JSON config import — **Verified on `main`**
- Frontend workspaces (`OptimizationSetupPage`, dynamic `SearchSpaceEditor` with live conditional-aware Grid Search combination counter, `OptimizationMonitorPage`, 6 zero-dependency accessible SVG charts in `OptimizationChartsPanel`, `OptimizationResultsPanel`, and `OptimizationHistoryPage`) plus Standard Training vs. Automated Optimization navigation toggles — **Verified on `main`**
- Verified test & quality gates on `main`: **316 backend tests**, **54 frontend tests (28 files)**, Ruff (`check` & `format`), ESLint, Vite production build, `pip check`, zero new mandatory dependencies, and measured real CPU benchmarks: 0.476s Classification Random Search (400×8, 3-fold CV, 13 trials), 0.184s Regression Grid Search (400×8, 3-fold CV, 11 trials), 0.037s cooperative cancellation, and 0.08ms grid-explosion guard.
- See [hyperparameter-optimization.md](../features/hyperparameter-optimization.md), [ADR-010](../decisions/ADR-010-hyperparameter-optimization-architecture.md), and [M8_PROGRESS.md](milestones/M8_PROGRESS.md).

## Milestone 9 (`AML-090`) — Comprehensive Model Evaluation & Comparison (Verified on `main`)

- Pure, framework-agnostic unified evaluation engine (`backend/app/ml_engine/evaluation/`): provenance & source governance (`sources.py`), zero-refit trusted artifact predictions (`predictions.py`), controlled held-out evaluation & reuse tracking (`held_out.py`), raw/normalized confusion matrices (`classification_cm.py`), detailed classification reports (`classification_report.py`), binary/multiclass OvR ROC (`roc_analysis.py`) & PR curves (`pr_analysis.py`), empirical probability calibration & dev-only calibrator (`calibration.py`), vectorized $O(N \log N + G \log N)$ dev-only threshold analysis (`threshold_analysis.py`), bounded redacted error diagnostics (`classification_errors.py`), 10-metric original-unit regression reports (`regression_metrics.py`), exact full-data residual summaries & bounded scatters (`regression_residuals.py`), advanced regression diagnostics (`regression_advanced.py`), generalization gaps (`generalization.py`), honest uncertainty & paired Wilcoxon comparisons (`uncertainty.py`), baseline lift (`baseline.py`), strict cross-run compatible comparison (`comparison.py`), evidence-based insights (`insights.py`), and 4-format JSON/CSV/HTML/Markdown reports (`reports.py`) — **Verified on `main`**
- SQLAlchemy `ModelEvaluation` ORM model, Alembic migration `0006_create_evaluation_tables` (held-out immutability & idempotency fingerprints), `SQLAlchemyEvaluationRepository`, isolated subprocess worker & startup recovery (`evaluation_worker.py`, `evaluation_executor.py`), `EvaluationService`, and 17 REST API endpoints (`backend/app/api/evaluation.py`) with strict CSP/nosniff/no-store report headers — **Verified on `main`**
- Frontend workspaces (`EvaluationWorkspacePage`, `ClassificationEvaluationDashboard`, `RegressionEvaluationDashboard`, `ModelComparisonPage`, `FinalEvaluationReviewPage`, `EvaluationHistoryPage`) wired into `App.jsx` and `DashboardPage.jsx` — **Verified on `main`**
- Verified test & quality gates on `main`: **358 backend tests**, **60 frontend tests (34 files)**, Ruff (`check` & `format`), ESLint, Vite production build (779ms), `pip check`, zero new mandatory dependencies, and real 10k-row CPU benchmarks: 146.8ms binary classification full suite (incl. 200-sample bootstrap), 125.4ms 10-class multiclass suite, 9.2ms regression full diagnostics, and 0.1ms 4-format report render.
- See [model-evaluation.md](../features/model-evaluation.md), [ADR-011](../decisions/ADR-011-unified-model-evaluation-architecture.md), and [M9_PROGRESS.md](milestones/M9_PROGRESS.md).

## Milestone 10 (`AML-100`) — Explainable Artificial Intelligence (XAI) (Verified & Integrated)

- Pure `ml_engine/explainability/` engine covering 7 methods (`native_importance`, `linear_coefficients`, `permutation_importance`, optional `shap`, optional `lime`, `partial_dependence`, `ice`), dual feature lineage (`feature_lineage` exposed via API), leakage-safe `SplitManifestStore` data selection (with train/val/test overlap guard), zero-refit `TrainingArtifactStore` integration, binary `decision_function` class orientation, M9 calibration/threshold disclosures (`threshold_score_type`), and standalone + combined reports — **Verified & Integrated**
- SQLAlchemy `ExplainabilityRun`, Alembic migration `0007_create_explainability_tables`, `SQLAlchemyExplainabilityRepository`, isolated subprocess worker (`ExplainabilityJobManager`, `explainability_worker.py`) with path redaction & startup recovery, 12 REST API endpoints with CSP/nosniff/no-store report headers, and React `ExplainabilityWorkspacePage` + 6 accessible SVG charts + combined report links (`#/explainability`) — **Verified & Integrated**
- Verified test & quality gates: **392 backend tests**, **62 frontend tests (36 files)**, Ruff (`check` & `format`), ESLint (0 errors / 0 warnings), Vite production build, `pip check`, zero new mandatory dependencies.
- See [explainable-ai.md](../features/explainable-ai.md), [ADR-012](../decisions/ADR-012-explainable-ai-architecture.md), and [M10_PROGRESS.md](milestones/M10_PROGRESS.md).

## Not Yet Implemented (Future Milestones & Human Actions)

- Pushing integrated `main` to `origin/main` and configuring GitHub branch protection rules (human action).
- Milestone 11+: External model export (`GET /api/models/{id}/download`), single/batch predictions (`POST /api/models/{id}/predict`), and Docker Compose packaging.
- Post-v1.0: Multi-user authentication, authorization, rate limiting, PostgreSQL migration, and object storage backend.
