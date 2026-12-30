# Verified Milestone Status

This document records **only verified implementation state**—never planned features.

---

## Milestone 1 & 1.1 — Foundation, Hardening & Governance (Verified on `main`)

- FastAPI app factory, health endpoints (`GET /`, `GET /api/health`), environment-driven `Settings`, `.env.example`, structured logging, restrictive CORS, generic HTTP 500 redaction — **Verified**
- Hardened CSV/XLSX loader & basic analyzer — **Verified**
- AI governance (`AGENTS.md`, `backend/AGENTS.md`, `frontend/AGENTS.md`), step-based commit policy, GitHub templates & CI workflow — **Verified**

## Milestone 2A (`AML-020`) — Shared Database & Dataset Foundation (Verified on `main`)

- SQLAlchemy 2.x `DatabaseManager` (SQLite WAL/FK/busy_timeout), Alembic migration `0001_create_datasets_table`, `Dataset` ORM model, `DatasetRepository`, hardened `LocalStorageService`, shared Pydantic contracts, `DatasetAccessService`, and independent router boundaries — **Verified**

## Milestone 2B (`AML-021`) — Dataset Upload & Lifecycle Management (Verified on `main`)

- Backend endpoints: `POST /api/datasets/upload`, `GET /api/datasets`, `GET /api/datasets/{dataset_id}`, `PATCH /api/datasets/{dataset_id}`, `GET /api/datasets/{dataset_id}/download`, `DELETE /api/datasets/{dataset_id}` — **Verified**
- Frontend `DatasetUploadCard`, `DatasetListCard`, `DatasetManagementSection`, Vitest + Testing Library setup — **Verified**
- See [docs/features/dataset-management.md](../features/dataset-management.md).

## Milestone 2C (`AML-022`) & Milestone 2 Audit — Verified Locally (Pending Merge to `main`)

- Backend endpoints: `GET /api/datasets/{dataset_id}/preview` (bounded pagination, strict JSON) and `GET /api/datasets/{dataset_id}/analysis` (extended semantic type inference, quartiles/std, observational quality indicators, content-keyed in-process LRU cache) — **Verified locally**
- Frontend workspace (`#/datasets/<dataset_id>`): `DatasetDetailPage`, interactive paginated `DatasetPreviewTable`, `DatasetQualityView`, and `DatasetStatisticsView`, plus CI Vitest gate and navigation/upload pagination resets — **Verified locally**
- Bundled synthetic CSV and XLSX example datasets under `examples/` verified by automated tests — **Verified locally**
- Full Milestone 2 quality audit passed locally: **88 backend tests**, **14 frontend tests**, Ruff, ESLint, Vite build, `pip check`, `pip-audit` (0 vulns), `npm audit` (0 vulns), 18-step E2E workflow, and independent statistics cross-check — **Verified locally** (awaiting human authorization to merge `feature/aml-022-dataset-preview-analysis` into `main`).
- See [docs/features/dataset-preview-analysis.md](../features/dataset-preview-analysis.md).

## Milestone 3 (`AML-030`) — Exploratory Data Analysis & Interactive Visualization (Verified on `main`)

- Pure read-only EDA package (`backend/app/ml_engine/eda/`), 9 bounded EDA REST endpoints, bounded `EDACache`, and interactive 8-section frontend EDA workspace with custom accessible SVG charts — **Verified on `main`** (`523f6b7`).
- See [docs/features/exploratory-data-analysis.md](../features/exploratory-data-analysis.md) and [ADR-005](../decisions/ADR-005-eda-architecture-and-charts.md).

## Milestone 4 (`AML-040`) — Data Preprocessing & Feature Engineering (Verified Locally — Pending Merge to `main`)

- Pure, leakage-safe preprocessing & feature engineering engine (`backend/app/ml_engine/preprocessing/`): declarative config schemas & validation, missing/duplicate/outlier handling, One-Hot & Ordinal encoding, numerical scalers, domain-validated transformations, column management, bounded feature engineering, reusable 3-stage `TabularPreprocessor`, deterministic rule-based recommendations, isolated before-and-after previews, and safe JSON config export/import — **Verified locally**
- SQLAlchemy model `PreprocessingConfiguration`, Alembic migration `0002_create_preprocessing_configurations_table` (`ON DELETE CASCADE`), `SQLAlchemyPreprocessingConfigRepository`, and 12 Preprocessing REST API endpoints with bounded `PreprocessingCache` — **Verified locally**
- Frontend Preprocessing Workspace (`#/datasets/<dataset_id>/preprocessing`): Automatic Recommendations, Manual Step Builder, `VisualPipelinePanel`, `PreprocessingComparisonPanel`, versioned Saved Configs, and JSON export/import — **Verified locally**
- Full Milestone 4 validation passed locally: **158 backend tests**, **25 frontend tests**, Ruff, ESLint, Vite production build, `pip check`, zero new Python/npm dependencies, and measured 30.6 ms full `fit_transform` on 10,000 rows — **Verified locally** (awaiting human authorization to merge `feature/aml-040-data-preprocessing` into `main`).
- See [docs/features/data-preprocessing.md](../features/data-preprocessing.md) and [ADR-006](../decisions/ADR-006-preprocessing-pipeline-architecture.md).

## Milestone 5 (`AML-050`) — ML Problem Configuration & Reproducible Data Splitting (Verified Locally — Pending Merge to `main`)

- Pure, leakage-safe ML experiment configuration & splitting package (`backend/app/ml_engine/experiments/`): problem type recommendations (`problem_detection.py`), target & feature validation (`target_validation.py`, `feature_validation.py`), strict versioned config & immutable snapshot schemas (`config.py`), pre-/post-split preparation boundaries (`preparation_boundaries.py`), 2-way & 3-way random/stratified/group/chronological splitting (`data_splitter.py`), partition quality diagnostics (`split_quality.py`), 7 cross-validation strategies (`cross_validation.py`), 5 config-only class imbalance strategies (`imbalance.py`), 17 task-aware evaluation metrics (`metrics_registry.py`), local resource profiles (`resources.py`), and comprehensive readiness validation (`experiment_validation.py`) — **Verified locally**
- SQLAlchemy models (`Experiment`, `DatasetSplit`, `ExperimentSnapshot`), Alembic migration `0003_create_experiments_and_splits_tables`, `SQLAlchemyExperimentRepository`, SHA-256-verified `SplitManifestStore` behind `LocalStorageService("reports")`, and 18 ML Experiment & Catalog REST API endpoints (zero fake `/train` endpoint) — **Verified locally**
- Frontend Experiment Management Workspace (`#/experiments`) and 10-step Guided ML Setup Wizard (`#/experiments/new`, `#/experiments/<id>`) with Beginner/Advanced toggle, interactive partition visualizations, task-filtered CV/metrics/imbalance/resource controls, direct section-edit review tiles, readiness validation, and immutable snapshots — **Verified locally**
- Full Milestone 5 validation passed locally: **197 backend tests**, **34 frontend tests**, Ruff (`check` & `format`), ESLint, Vite production build, `pip check`, zero new Python/npm dependencies, and measured 16.6–22.9 ms split+manifest generation (~49–51 KB compact JSON) on 10,000 rows — **Verified locally** (awaiting human authorization to merge into `main`).
- See [docs/features/ml-experiment-configuration.md](../features/ml-experiment-configuration.md) and [ADR-007](../decisions/ADR-007-ml-experiment-and-splitting-architecture.md).

## Future Milestones (Not Yet Implemented)

- Remote GitHub push & branch protection rules (requires human action)
- Milestone 6 (v0.3): Bounded asynchronous multi-model training, cross-validation execution, held-out evaluation metrics, and model comparison
- Milestone 7 (v0.4): Best model selection, integrity-checked model export, single/batch predictions
- Milestone 8 (v1.0): Polish, full browser E2E tests, Docker Compose packaging
