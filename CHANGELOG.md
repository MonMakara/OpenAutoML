# Changelog

All notable changes to OpenAutoML will be documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Milestone 7 (`AML-070`) — Regression Training Engine
- **Added** task-aware supervised learning extensions (`backend/app/ml_engine/training/`) and regression specialization (`regression/`): 14 core scikit-learn regressors + 3 optional dependency-checked regressors registered in shared `DEFAULT_MODEL_REGISTRY` (`regression/models.py`), validated regressor hyperparameters & `TargetTransformConfig` (`configuration.py`), unified allowlisted estimator factory (`factory.py`), numerical target validator (`regression/target.py`), leakage-safe M4-integrated `RegressionTrainingPipeline` (`regression/pipeline.py`), optional training-only target transforms via `TransformedTargetRegressor` (`regression/target_transforms.py`), 10 hand-verified regression metrics including `smape`, `msle`, `rmsle` (`regression/metrics.py`, `experiments/metrics_registry.py`), `DummyRegressor` baselines (`regression/baseline.py`), regression trainer (`regression/trainer.py`), non-stratified regression cross-validation (`cross_validation.py`), multi-model regression runner & unified `execute_training_run()` dispatcher (`runner.py`), direction-aware `rank_candidates()` & development-only `refit_selected_regression_candidate()` (`comparison.py`), and bounded JSON-safe validation residual diagnostics (`regression/diagnostics.py`).
- **Extended** shared persistence, background execution, artifact store, and REST API without breaking database migrations: `problem_type`/`status` filters on `SQLAlchemyTrainingRepository.list_runs()` and `GET /api/training/runs`, `TrainingArtifactStore` regression pipeline bundles with SHA-256 verification, task-aware `training_worker.py` + `TrainingJobManager` exiting-process reaping, `GET /api/ml/regression/models` endpoint, and non-finite float (`NaN`/`Inf`) HTTP 422 JSON sanitization in `app/main.py`.
- **Extended** frontend training workspaces (`ModelSelectionPage`, `TrainingRunMonitorPage`, `TrainingHistoryPage`) and added `RegressionResultsPanel` (RMSE/MAE/MSE/visible negative R²/Median AE/MAPE/SMAPE) and `RegressionDiagnosticsCharts` (Actual vs. Predicted SVG, Residual vs. Predicted SVG, Residual Distribution histogram).
- **Added** ADR-009, `docs/features/regression-training.md`, `docs/project/milestones/M7_PROGRESS.md`, CPU regression benchmarks, static AST & API security audit tests, ML reliability/leakage audit tests, and full E2E regression + classification coexistence & restart verification tests (278 backend tests, 43 frontend tests, zero new dependencies).

### Milestone 6 (`AML-060`) — Classification Training Engine
- **Added** reusable, framework-agnostic ML training package (`backend/app/ml_engine/training/`) and classification specialization (`classification/`): authoritative algorithm registry (`registry.py`, `classification/models.py` with 11 core scikit-learn classifiers + 3 optional dependency-checked boosters), strict hyperparameter validation (`configuration.py`), allowlisted estimator factory (`classification/factory.py`), leakage-safe M4-integrated training pipeline (`classification/pipeline.py`), binary/multiclass label management (`classification/labels.py`), training-only class imbalance resampling (`imbalance.py`), hand-verified classification metric engine (`classification/metrics.py`), `DummyClassifier` baseline evaluation (`classification/baseline.py`), classification trainer (`classification/trainer.py`), shared-fold cross-validation (`cross_validation.py`), multi-model runner with transparent profiles (`runner.py`), and direction-aware candidate ranking & development-only refit (`comparison.py`).
- **Added** SQLAlchemy models (`TrainingRun`, `TrainingCandidate`, `TrainingArtifact`), Alembic migration `0004_create_training_tables`, `SQLAlchemyTrainingRepository`, isolated local subprocess background execution with bounded concurrency, safe cancellation & startup interrupted-run recovery (`training_worker.py`, `training_executor.py`), and SHA-256-verified internal pipeline artifact storage (`training_artifact_store.py`).
- **Added** 10 Classification Training REST API endpoints (`backend/app/api/training.py`) and frontend workspaces (`ModelSelectionPage`, `TrainingRunMonitorPage`, `ClassificationResultsPanel`, `TrainingHistoryPage`).
- **Added** persistent milestone recovery tracking policy (`AGENTS.md`, `team-workflow.md`, `docs/project/milestones/M6_PROGRESS.md`), ADR-008, `docs/features/classification-training.md`, CPU performance benchmarks, static AST & API security audit tests, ML reliability/leakage audit tests, and 26-step binary/multiclass E2E restart tests.

### Milestone 5 (`AML-050`) — Machine Learning Problem Configuration & Reproducible Data Splitting
- **Added** pure, leakage-safe ML experiment configuration & splitting package (`backend/app/ml_engine/experiments/`): problem type recommendations (`problem_detection.py`), target & feature selection validation (`target_validation.py`, `feature_validation.py`), strict versioned config & immutable snapshot schemas (`config.py`), pre-/post-split data preparation boundaries (`preparation_boundaries.py`), 2-way & 3-way random/stratified/group/chronological splitting (`data_splitter.py`), partition integrity diagnostics (`split_quality.py`), 7 cross-validation strategies (`cross_validation.py`), 5 config-only class imbalance strategies (`imbalance.py`), 17 task-aware evaluation metrics (`metrics_registry.py`), local resource profiles (`resources.py`), and comprehensive training-readiness validator (`experiment_validation.py`).
- **Added** SQLAlchemy models (`Experiment`, `DatasetSplit`, `ExperimentSnapshot`), Alembic migration `0003_create_experiments_and_splits_tables`, `SQLAlchemyExperimentRepository`, and compact SHA-256-verified `SplitManifestStore` behind `LocalStorageService("reports")`.
- **Added** 18 ML Experiment & Reference Catalog REST API endpoints under `backend/app/api/experiments.py` (with honest `draft` / `invalid` / `ready_for_training` statuses and zero fake `/train` endpoints) plus bounded checksum-keyed problem-recommendation caching.
- **Added** frontend Experiment Management Workspace (`#/experiments`) and 10-step Guided ML Setup Wizard (`#/experiments/new`, `#/experiments/<id>`) with Beginner/Advanced modes, interactive partition visualization (`SplitConfigPanel`), task-aware CV/metrics/imbalance/resource panels (`CrossValidationStepPanel`, `MetricsImbalanceStepPanel`, `ResourcesStepPanel`), and direct-edit readiness review (`ExperimentReviewPanel`).
- **Added** ADR-007, `docs/features/ml-experiment-configuration.md`, reproducibility & data-leakage audit tests, static AST & API security hardening tests, 10k-row splitting performance benchmarks, and 25-step classification/regression E2E restart persistence tests.

### Milestone 4 (`AML-040`) — Data Preprocessing & Feature Engineering
- **Added** leakage-safe, scikit-learn-compatible preprocessing engine (`backend/app/ml_engine/preprocessing/`): declarative configuration schemas & validator (`config.py`), missing value imputers & row helpers (`missing_values.py`), explicit duplicate handling (`duplicates.py`), training-fitted outlier clipping/flagging (`outliers.py`), One-Hot & Ordinal encoding (`encoding.py`), numerical scalers (`scaling.py`), domain-validated numerical transforms (`transformations.py`), column management (`column_management.py`), bounded feature engineering (`feature_engineering.py`), 3-stage `TabularPreprocessor` pipeline builder (`pipeline_builder.py`), rule-based recommendations (`recommendations.py`), isolated before-and-after previews (`preview.py`), and safe JSON config export/import (`portability.py`).
- **Added** SQLAlchemy model `PreprocessingConfiguration`, Alembic migration `0002_create_preprocessing_configurations_table` (with `ON DELETE CASCADE`), and `SQLAlchemyPreprocessingConfigRepository`.
- **Added** 12 Preprocessing REST API endpoints under `backend/app/api/preprocessing.py` with bounded `PreprocessingCache` and strict schema/size validation.
- **Added** frontend Preprocessing Workspace (`#/datasets/<dataset_id>/preprocessing`): Automatic Recommendations, Manual Step Builder, `VisualPipelinePanel`, `PreprocessingComparisonPanel` (reusing `BarHistogramChart`), versioned Saved Configs, and JSON export/import.
- **Added** ADR-006, `docs/features/data-preprocessing.md`, security regression tests, ML leakage-prevention audit tests, and 20-step E2E persistence tests.

### Milestone 3 (`AML-030`) — Exploratory Data Analysis & Interactive Visualization
- **Added** pure, framework-agnostic EDA package (`backend/app/ml_engine/eda/`) covering extended descriptive statistics (`descriptive.py`), univariate distributions (`univariate.py`), bivariate relationships (`bivariate.py`), Pearson/Spearman correlation matrices (`correlation.py`), missing value exploration & co-occurrence patterns (`missing_values.py`), IQR/Z-score statistical outlier detection (`outliers.py`), read-only candidate target exploration (`target.py`), deterministic rule-based insights (`insights.py`), and JSON/formula-safe CSV report export (`exporter.py`).
- **Added** 9 bounded EDA REST endpoints under `backend/app/api/eda.py` (`/api/datasets/{dataset_id}/eda/overview`, `univariate`, `bivariate`, `correlation`, `missing-values`, `outliers`, `target`, `insights`, `export`) backed by strict Pydantic schemas (`backend/app/schemas/eda.py`) and `EDAService` with a content-keyed bounded LRU cache (`EDACache`).
- **Added** interactive 8-section frontend EDA workspace (`#/datasets/<dataset_id>/eda`) with custom zero-dependency accessible SVG visualizations (`BarHistogramChart`, `BoxPlotChart`, `ScatterLineChart`, `HeatmapChart`), interactive controls, beginner statistical glossary (`GlossaryTip`), and JSON/CSV export actions.
- **Added** ADR-005 (`docs/decisions/ADR-005-eda-architecture-and-charts.md`), feature guide (`docs/features/exploratory-data-analysis.md`), and comprehensive unit, API, export, caching/performance, security regression, E2E, and frontend tests.

### Milestone 2 Integration & Quality Audit
- **Added** `npm test` (Vitest) execution to `.github/workflows/ci.yml` frontend CI job.
- **Fixed** dataset detail workspace state reset when switching between datasets (`key={selectedDatasetId}` in `frontend/src/App.jsx`) and reset `DatasetListCard` pagination to page 1 after uploading a new dataset.
- **Updated** `README.md`, `api-design.md`, `system-architecture.md`, `security-requirements.md`, and `milestone-status.md` to reflect verified Milestone 2 completion.

### Milestone 2C (`AML-022`) — Dataset Preview & Basic Analysis
- **Added** `GET /api/datasets/{dataset_id}/preview` with deterministic bounded pagination (`page`, `page_size`, `column_dtypes`, strict RFC 8259 JSON) and `GET /api/datasets/{dataset_id}/analysis` with a bounded content-keyed in-process LRU cache (`AnalysisCache`).
- **Extended** `backend/app/ml_engine/dataset_analyzer.py` with semantic column type inference (`numerical`, `categorical`, `boolean`, `datetime`, `text`, `unknown`), duplicate/missing percentages, sample `std` (`ddof=1`), quartiles (`q1`, `q3`), finite/non-finite counts, observational quality indicators, and methodology notes.
- **Added** frontend inspection workspace (`#/datasets/<dataset_id>`): `DatasetDetailPage`, interactive `DatasetPreviewTable`, `DatasetQualityView`, `DatasetStatisticsView`, and Vitest tests.
- **Added** synthetic example datasets (`examples/sample_mixed_profile.csv`, `examples/sample_retail_metrics.xlsx`) with automated validation tests.

### Milestone 2B (`AML-021`) — Dataset Upload & Lifecycle Management
- **Added** secure dataset management service and REST endpoints: `POST /api/datasets/upload`, `GET /api/datasets`, `GET /api/datasets/{dataset_id}`, `PATCH /api/datasets/{dataset_id}`, `GET /api/datasets/{dataset_id}/download`, and `DELETE /api/datasets/{dataset_id}`.
- **Added** frontend `DatasetUploadCard` (drag-and-drop, measurable XHR progress, retry), `DatasetListCard` (pagination, rename, download, delete confirmation), Vitest + Testing Library setup, and infinite-fetch-loop fix.
- **Updated** `.gitignore` to exclude SQLite WAL/SHM sidecar files (`*.db-wal`, `*.db-shm`).

### Milestone 2A (`AML-020`) — Shared Database & Dataset Foundation
- **Added** SQLAlchemy 2.x `DatabaseManager` with SQLite WAL/foreign-key/busy-timeout PRAGMAs, session/transaction scoping, and Alembic migration setup (`backend/app/core/database.py`, `backend/app/core/migrations.py`, `backend/alembic/`).
- **Added** `Dataset` metadata ORM model (`backend/app/models/dataset.py`) with UUID primary keys, `UTCDateTime`, constraints, indexes, and initial migration `0001_create_datasets_table`.
- **Added** `DatasetRepository` protocol and `SQLAlchemyDatasetRepository` (`backend/app/repositories/dataset_repository.py`) with bounded pagination and service-owned transactions.
- **Hardened** `LocalStorageService` (`backend/app/core/storage.py`) with `StorageService` protocol, streaming SHA-256 uploads, symlink refusal (`O_NOFOLLOW`), exclusive no-overwrite creation (`O_EXCL`), per-file and total storage quotas, permission/`ENOSPC` handling, and temporary file cleanup.
- **Added** shared dataset Pydantic v2 contracts (`backend/app/schemas/common.py`, `backend/app/schemas/dataset.py`) and strict JSON preview serialization for dates, decimals, bytes, and custom objects.
- **Added** shared integration boundaries (`backend/app/services/exceptions.py`, `backend/app/services/dataset_access.py`, `backend/app/api/dependencies.py`, `backend/app/api/router.py`, independent routers `dataset_management.py` and `dataset_inspection.py`) and parallel task specs (`AML-021`, `AML-022`).

### Workflow & Governance
- **Changed** AI-agent and team workflow policies (`AGENTS.md`, `CONTRIBUTING.md`, `docs/development/team-workflow.md`, `docs/development/definition-of-done.md`) to enforce mandatory step-based Conventional Commits on development branches with automatic local commit authorization and per-step commit reporting.

### Milestone 1.1 — Foundation Hardening & Collaborative Setup
- **Added** root `AGENTS.md`, `backend/AGENTS.md`, and `frontend/AGENTS.md` AI-agent governance manuals.
- **Added** GitHub issue templates (development task, feature request, bug report), pull request template, and GitHub Actions CI workflow (`.github/workflows/ci.yml`).
- **Added** environment-driven backend `Settings` (`backend/app/core/config.py`), `.env.example`, and structured logging (`backend/app/core/logging.py`).
- **Added** `LocalStorageService` (`backend/app/core/storage.py`) with UUID storage keys, display filename sanitization, and path-traversal containment.
- **Hardened** dataset loading (`backend/app/ml_engine/dataset_loader.py`) with XLSX ZIP-slip/zip-bomb checks, CSV NUL-byte detection, row/column limits, duplicate/blank header normalization, and strict JSON float handling.
- **Fixed** potential duplicate-column crash and non-finite (`inf`/`-inf`) JSON serialization issues in `dataset_analyzer.py`.
- **Hardened** FastAPI CORS defaults and added generic HTTP 500 error redaction in `backend/app/main.py`.
- **Improved** frontend API client (`frontend/src/services/api.js`) with `AbortController` timeouts/cancellation and added accessibility attributes to `StatusBadge`.
- **Added** Ruff (`backend/pyproject.toml`), ESLint (`frontend/eslint.config.js`), `backend/requirements-dev.txt`, and 21 new config/storage/security regression tests.
- **Added** structured documentation under `docs/` (architecture, security threat model, development workflow, project roadmap/status, and ADRs), plus `CONTRIBUTING.md`, `SECURITY.md`, and `CODE_OF_CONDUCT.md`.

## [0.1.0-foundation] — Milestone 1
- **Added** initial FastAPI application (`GET /`, `GET /api/health`).
- **Added** initial CSV/XLSX dataset loader and basic dataset analyzer.
- **Added** initial React + Vite frontend scaffold with backend health display.
- **Added** initial 16 backend unit and health tests.
- **Added** `.gitignore`, `LICENSE` (MIT), local `storage/` layout, and initial `README.md`.
