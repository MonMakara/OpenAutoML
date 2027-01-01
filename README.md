# OpenAutoML

OpenAutoML is an open-source Automated Machine Learning (AutoML) web platform for tabular datasets (CSV and Excel). Its goal is to make machine learning accessible to beginners, students, developers, and data analysts without requiring them to write training code manually.

> **Current Status (Milestones 1–13 Verified — Model Export, Prediction & Local Inference):**  
> OpenAutoML supports CSV/XLSX upload & immutable dataset versioning, paginated preview & profiling, read-only Exploratory Data Analysis (EDA), leakage-safe Data Preprocessing & Feature Engineering, ML Experiment Configuration & Reproducible Data Splitting, a task-aware Supervised Training Engine for Classification and Regression, Automated Hyperparameter Tuning & Optimization, Unified Model Evaluation & Comparison, Explainable Artificial Intelligence (XAI), Unified Background Execution & Job Management (Milestone 11), Experiment Management, Model Registry & Reproducibility (Milestone 12), and **Milestone 13: Model Export, Prediction & Local Inference** (pure `backend/app/inference/` domain layer & Alembic migration `0010`, SHA-256-verified registered model resolution & bounded LRU caching, dynamic schema-driven single-record prediction with zero refitting and advisory warnings, local M10 XAI prediction explanations, chunked CSV/XLSX batch prediction via M11 `UnifiedJobRuntime` with explicit column mapping & formula-safe CSV/JSON/XLSX downloads, privacy-by-default prediction history, portable ZIP model packages with `checksums.json`, prediction parity verification, optional runtime-gated ONNX compatibility checks, syntactically verified integration examples, and React Local Predictions `#/predictions` & Model Export workspaces).  
> Packaging, deployment hardening, and authentication/multi-user milestones follow in Milestone 14+. See [docs/project/milestone-status.md](docs/project/milestone-status.md).

> **Deployment Trust Model:** OpenAutoML currently supports **trusted local, single-user operation only**. Authentication, authorization, rate limiting, and multi-tenant isolation are **not yet implemented**. Do not expose this application directly to the public internet. See [SECURITY.md](SECURITY.md).

---

## Currently Implemented Capabilities

- **Backend (`backend/`):**
  - FastAPI app factory with environment-driven `Settings` (`backend/app/core/config.py`), `.env.example`, structured logging, restrictive CORS defaults, `ServiceError` mapping, and generic HTTP 500 redaction.
  - SQLite database foundation (`backend/app/core/database.py`, SQLAlchemy 2.x with WAL/FK/busy_timeout PRAGMAs) and Alembic migrations (`backend/alembic/`).
  - Containment-enforced `LocalStorageService` (`backend/app/core/storage.py`) using UUID4 storage keys, streaming SHA-256 checksums, symlink refusal (`O_NOFOLLOW`), exclusive no-overwrite writes (`O_EXCL`), per-file and total storage quotas, and temporary file cleanup.
  - Dataset Upload & Lifecycle API (`POST /api/datasets/upload`, `GET /api/datasets`, `GET/PATCH/DELETE /api/datasets/{dataset_id}`, `GET /api/datasets/{dataset_id}/download`).
  - Dataset Preview & Basic Analysis API (`GET /api/datasets/{dataset_id}/preview`, `GET /api/datasets/{dataset_id}/analysis`) with bounded pagination, strict RFC 8259 JSON serialization, semantic column type inference, quartiles/std statistics, and a bounded content-keyed in-process LRU cache.
  - Exploratory Data Analysis (EDA) API (`/api/datasets/{dataset_id}/eda/overview`, `univariate`, `bivariate`, `correlation`, `missing-values`, `outliers`, `target`, `insights`, and `export`) backed by pure, read-only statistical modules (`backend/app/ml_engine/eda/`), bounded LRU caching, and formula-injection-protected CSV/JSON report exports.
  - Data Preprocessing & Feature Engineering API (`/api/datasets/{dataset_id}/preprocessing/*` and `/api/preprocessing/configurations/*`) backed by scikit-learn-compatible, leakage-safe pipelines (`backend/app/ml_engine/preprocessing/`), Alembic migration `0002` (`preprocessing_configurations`), isolated exploratory previews, and strict JSON config export/import.
  - ML Experiment Configuration & Splitting API (18 endpoints under `/api/ml/*`, `/api/datasets/{dataset_id}/ml/problem-recommendation`, and `/api/experiments/*`) backed by pure leakage-safe experiment/splitting modules (`backend/app/ml_engine/experiments/`), Alembic migration `0003` (`experiments`, `dataset_splits`, `experiment_snapshots`), and SHA-256-verified compact JSON split manifests (`SplitManifestStore`).
  - Supervised Training Engine API (11 endpoints under `/api/ml/classification/models`, `/api/ml/regression/models`, and `/api/training/runs/*` with `problem_type`/`status` filtering) backed by `backend/app/ml_engine/training/` (shared core + `classification/` + `regression/`), Alembic migration `0004` (`training_runs`, `training_candidates`, `training_artifacts`), isolated local subprocess execution (`TrainingJobManager`), and SHA-256-verified internal model artifacts (`TrainingArtifactStore`).
  - Hyperparameter Optimization API (14 endpoints under `/api/ml/optimization/methods`, `/api/ml/models/{model_id}/search-space`, `/api/optimization/runs/*`, and `/api/optimization/configs/validate-import`) backed by `backend/app/ml_engine/optimization/`, Alembic migration `0005` (`optimization_runs`, `optimization_trials`, `optimization_artifacts`), isolated subprocess execution with continuation resume (`OptimizationJobManager`), and formula-safe CSV/JSON exports.
  - Model Evaluation & Comparison API (17 endpoints under `/api/evaluations/*`) backed by `backend/app/ml_engine/evaluation/`, Alembic migration `0006` (`model_evaluations` with held-out immutability & idempotency fingerprints), isolated subprocess execution (`EvaluationJobManager`), bounded diagnostic payloads in `LocalStorageService("reports")`, and 4-format JSON/CSV/HTML/Markdown report downloads.
  - Explainable AI (XAI) API (12 endpoints under `/api/explainability/*`) backed by `backend/app/ml_engine/explainability/`, Alembic migration `0007` (`explainability_runs`), SHA-256-verified results blobs in `LocalStorageService("reports")`, isolated subprocess execution (`ExplainabilityJobManager`), and standalone + combined M9/M10 reports.
  - Unified Background Execution & Job Management API (15 endpoints under `/api/jobs/*` and `/api/system/*`) backed by `backend/app/jobs/` and `UnifiedJobRuntime`, Alembic migration `0008` (`background_jobs`, `job_attempts`, `job_dependencies`, `job_events`, `scheduler_leases`), resource-aware priority scheduling, fencing-token worker ownership, genuine system/worker telemetry, validated live local execution settings, and reference-aware storage maintenance.
  - Experiment Lifecycle, Dataset Versioning, Model Registry & Reproducibility API (39 endpoints under `/api/datasets/{id}/versions*`, `/api/experiments/*`, `/api/lifecycle/*`, `/api/models/registry*`, `/api/models/versions/*`, and `/api/reproductions*`) backed by pure `backend/app/lifecycle/` services and Alembic migration `0009` (10 lifecycle/registry tables + additive `experiments` columns), zero-copy SHA-256-verified model registration, structured Model Cards, bounded acyclic lineage DAGs, controlled M11-routed reproductions, safe exports, validated untrusted JSON imports, and reference-aware deletion guards.
  - Local Prediction & Model Export API (18 endpoints under `/api/models/versions/{id}/*`, `/api/models/registry/{id}/predict`, `/api/predictions/*`, and `/api/model-exports/*`) backed by pure `backend/app/inference/` services, Alembic migration `0010` (`prediction_runs`, `model_exports`), bounded SHA-256-checked artifact caching, schema-driven validation & zero-refit binary/multiclass/regression prediction, M10 local prediction explanations, M11 background chunked CSV/XLSX batch prediction & formula-safe CSV/JSON/XLSX downloads, portable ZIP model package exports with parity verification, optional runtime-gated ONNX checks, and generated integration examples.
- **Frontend (`frontend/`):**
  - Dashboard with live backend health status, drag-and-drop / file-picker CSV & XLSX upload with measurable transfer progress, dataset management table (pagination, inline rename, download, delete confirmation), dataset detail workspace (`#/datasets/<dataset_id>`) with **Immutable Dataset Versions** tab, 8-section **EDA Workspace** (`#/datasets/<dataset_id>/eda`), **Preprocessing Workspace** (`#/datasets/<dataset_id>/preprocessing`), **ML Experiments Workspace, Guided Setup Wizard & Lifecycle Hub** (`#/experiments`, `#/experiments/new`, `#/experiments/<id>`, `#/experiments/<id>/hub`), **Supervised Training Workspace** (`#/training/new`, `#/training/<run_id>`, `#/training`), **Hyperparameter Optimization Workspace** (`#/optimization/new`, `#/optimization/<run_id>`, `#/optimization`), **Model Evaluation & Comparison Workspace** (`#/evaluations`, `#/evaluations/<id>`, `#/evaluations/compare` with Historical & Registry Comparison, `#/evaluations/final`), **Explainable AI (XAI) Workspace** (`#/explainability`), **Unified Job Center (`#/jobs`), System Resources Dashboard (`#/system/resources`), and Job Detail Monitor (`#/jobs/<job_id>`)**, **Centralized Model Registry (`#/models`)** with embedded **Model Export & Integration Examples Workspace**, **Reproducibility Workspace (`#/reproducibility`)**, and **Local Model Predictions Workspace (`#/predictions`)** (Single, Batch, and Prediction & Export History tabs).
- **Synthetic Example Datasets (`examples/`):**
  - Bundled `examples/sample_mixed_profile.csv` and `examples/sample_retail_metrics.xlsx` (zero personal data) covering numerical, categorical, boolean, datetime, text, missing values, duplicates, constant columns, and mixed scalar types.
- **Quality, Security & Governance:**
  - `AGENTS.md` hierarchy, GitHub issue/PR templates, GitHub Actions CI (`.github/workflows/ci.yml`), Ruff, pytest, pip-audit, Vitest, ESLint, Vite build, and npm audit.

---

## Technology Stack

- **Backend:** Python (3.11–3.14; CI baseline 3.12), FastAPI, Uvicorn, pandas, NumPy, openpyxl, scikit-learn, joblib, SQLAlchemy 2.x, Alembic, SQLite, pytest, Ruff, pip-audit
- **Frontend:** React 19, Vite 6, JavaScript, Modern CSS, Vitest, Testing Library, ESLint (Node.js 22 LTS recommended)

---

## Prerequisites (Linux / Ubuntu)

- **Python 3.11–3.14** with `venv` and `pip`
- **Node.js 18+ (22 LTS recommended)** and **npm**
- **Git**

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip nodejs npm git
```

---

## Installation & Environment Setup

### 1. Clone and Configure Environment (Optional)

```bash
git clone https://github.com/MonMakara/OpenAutoML.git
cd OpenAutoML
cp .env.example .env
```

### 2. Backend Setup & Database Migration

```bash
# Create and activate an isolated Python virtual environment
python3 -m venv backend/.venv
source backend/.venv/bin/activate

# Install backend runtime, test, lint, and audit dependencies
pip install -r backend/requirements-dev.txt

# Initialize/migrate the local SQLite database (creates storage/openautoml.db)
cd backend
alembic upgrade head
cd ..
```

### 3. Frontend Setup

```bash
cd frontend
npm install
cd ..
```

---

## Running the Application

Start the backend and frontend in separate terminals.

### Backend (FastAPI)

```bash
source backend/.venv/bin/activate
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- API root: `http://127.0.0.1:8000/`
- Health check: `http://127.0.0.1:8000/api/health`
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`

### Frontend (React + Vite)

```bash
cd frontend
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` requests to `http://127.0.0.1:8000`. You can immediately test by uploading `examples/sample_mixed_profile.csv` or `examples/sample_retail_metrics.xlsx`.

---

## Current API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Welcome payload with health and docs links |
| `GET` | `/api/health` | Backend health and version |
| `POST` | `/api/datasets/upload` | Validate, store, and register a CSV or XLSX dataset (`201`) |
| `GET` | `/api/datasets` | List datasets with bounded pagination (`limit`, `offset`, `status`) |
| `GET` | `/api/datasets/{dataset_id}` | Retrieve dataset metadata (excludes internal `storage_key`) |
| `PATCH` | `/api/datasets/{dataset_id}` | Rename dataset `display_name` |
| `GET` | `/api/datasets/{dataset_id}/download` | Stream original uploaded file with attachment headers |
| `DELETE` | `/api/datasets/{dataset_id}` | Safely delete dataset file and metadata record |
| `GET` | `/api/datasets/{dataset_id}/preview` | Return paginated preview rows and column dtypes (`page`, `page_size`) |
| `GET` | `/api/datasets/{dataset_id}/analysis` | Return basic dataset profile, quality observations, and numerical stats |
| `GET` | `/api/datasets/{dataset_id}/eda/overview` | Extended EDA overview, column catalog, descriptive stats, and limits |
| `POST` | `/api/datasets/{dataset_id}/eda/univariate` | Single-column distribution chart & statistics |
| `POST` | `/api/datasets/{dataset_id}/eda/bivariate` | Two-column relationship chart & statistics |
| `POST` | `/api/datasets/{dataset_id}/eda/correlation` | Pearson / Spearman correlation matrix and high-correlation pairs |
| `POST` | `/api/datasets/{dataset_id}/eda/missing-values` | Missingness counts, co-occurrence patterns, and sampled matrix |
| `POST` | `/api/datasets/{dataset_id}/eda/outliers` | IQR and Z-score statistical outlier candidates |
| `POST` | `/api/datasets/{dataset_id}/eda/target` | Read-only candidate target exploration and warnings |
| `POST` | `/api/datasets/{dataset_id}/eda/insights` | Deterministic rule-based statistical observations |
| `POST` | `/api/datasets/{dataset_id}/eda/export` | Downloadable JSON analysis report or formula-safe CSV summary |
| `GET` | `/api/datasets/{dataset_id}/preprocessing/options` | Allowlisted preprocessing operations, column catalog, limits, and guidance |
| `POST` | `/api/datasets/{dataset_id}/preprocessing/recommendations` | Deterministic rule-based preprocessing recommendations & starter config |
| `POST` | `/api/datasets/{dataset_id}/preprocessing/validate` | Validate declarative preprocessing configuration against dataset |
| `POST` | `/api/datasets/{dataset_id}/preprocessing/preview` | Isolated before-and-after exploratory preprocessing preview |
| `POST` | `/api/datasets/{dataset_id}/preprocessing/configurations` | Save validated preprocessing configuration (`201`) |
| `GET` | `/api/datasets/{dataset_id}/preprocessing/configurations` | List persisted configurations for a dataset |
| `GET/PATCH/DELETE` | `/api/preprocessing/configurations/{id}` | Retrieve, version-update, or delete saved configuration |
| `POST` | `/api/preprocessing/configurations/{id}/duplicate` | Duplicate saved configuration (`201`) |
| `GET` | `/api/preprocessing/configurations/{id}/export` | Export declarative preprocessing configuration as strict JSON |
| `POST` | `/api/datasets/{dataset_id}/preprocessing/configurations/import` | Validate and import a declarative JSON configuration for review |
| `GET` | `/api/ml/problem-types`, `metrics`, `splitting-strategies`, `cross-validation-strategies`, `imbalance-strategies`, `resource-profiles` | Reference catalogs for task-aware ML experiment configuration |
| `POST` | `/api/datasets/{dataset_id}/ml/problem-recommendation` | Analyze target column and return confirmable problem recommendation |
| `POST/GET` | `/api/experiments` | Create draft experiment (`201`) or list experiments with pagination |
| `GET/PATCH/DELETE` | `/api/experiments/{experiment_id}` | Retrieve, version-update, or delete experiment & its split manifests |
| `POST` | `/api/experiments/{experiment_id}/duplicate` | Duplicate experiment into a fresh v1 draft (`201`) |
| `POST` | `/api/experiments/{experiment_id}/validate` | Run comprehensive training-readiness validation (`ready_for_training` / `invalid`) |
| `POST/GET` | `/api/experiments/{experiment_id}/split` | Generate (`201`) or checksum-verified retrieve reproducible split manifest |
| `POST/GET` | `/api/experiments/{experiment_id}/snapshot`, `snapshots` | Freeze (`201`) or list immutable configuration snapshots |
| `GET` | `/api/ml/classification/models` | Authoritative registry of 11 core + 3 optional classifiers, profiles, and baselines |
| `GET` | `/api/ml/regression/models` | Authoritative registry of 14 core + 3 optional regressors, profiles, baselines, and target transforms |
| `POST/GET` | `/api/training/runs` | Submit non-blocking classification or regression training run (`201`) or list filtered run history (`problem_type`, `status`) |
| `GET` | `/api/training/runs/{run_id}`, `status`, `results` | Retrieve run details, genuine live polling status, or ranked validation results |
| `POST` | `/api/training/runs/{run_id}/cancel` | Safely request cancellation of an active background training run |
| `GET` | `/api/training/runs/{run_id}/candidates`, `candidates/{candidate_id}` | List run candidates or inspect per-fold metrics, hyperparameters, and adjustments |
| `POST` | `/api/training/runs/{run_id}/refit` | Refit selected candidate on permitted dev data & store SHA-256-verified internal artifact (`201`) |
| `POST/GET` | `/api/optimization/runs`, `/api/ml/optimization/methods` | Hyperparameter optimization runs, search spaces, monitoring, resume, refit, and exports (14 endpoints) |
| `POST/GET` | `/api/evaluations`, `/api/evaluations/test-usage`, `/api/evaluations/compare` | Submit/idempotently deduplicate evaluations, inspect prior test usage, and compare compatible runs |
| `GET/POST` | `/api/evaluations/{id}`, `status`, `metrics`, `diagnostics`, `confusion-matrix`, `roc`, `precision-recall`, `calibration`, `threshold-analysis`, `errors`, `residuals`, `cancel`, `report` | Inspect classification/regression evaluation results & SVG diagnostics, cancel active jobs, or download JSON/CSV/HTML/Markdown reports |
| `GET/POST` | `/api/explainability/methods`, `runs`, `local` | Capability registry, global XAI runs (sync or background), and local single-observation explanations |
| `GET/POST` | `/api/explainability/runs/{id}`, `status`, `cancel`, `importance`, `shap`, `partial-dependence`, `ice`, `export`, `combined-report` | Inspect XAI sections, cancel active background runs, or download standalone & combined M9+M10 reports |

Full contract details: [docs/architecture/api-design.md](docs/architecture/api-design.md).

---

## Running Tests & Quality Checks

### Backend

```bash
source backend/.venv/bin/activate
cd backend
ruff check .
ruff format --check .
pytest -v
pip check
pip-audit -r requirements.txt
```

### Frontend

```bash
cd frontend
npm test
npm run lint
npm run build
npm audit --audit-level=high
```

---

## Troubleshooting

- **`Unable to list datasets` / `no such table: datasets`**: Run `cd backend && .venv/bin/alembic upgrade head` to initialize the local SQLite schema.
- **`ModuleNotFoundError: No module named 'app'`**: Run `uvicorn`, `alembic`, and `pytest` from inside `backend/` with `backend/.venv` activated.
- **Frontend shows "Backend offline"**: Confirm `uvicorn` is running on `127.0.0.1:8000` and check `OPENAUTOML_CORS_ORIGINS` if running Vite on another port.
- **Startup fails with `OPENAUTOML_DEBUG` error**: Debug mode is intentionally blocked when `OPENAUTOML_ENV=production`. Set `OPENAUTOML_DEBUG=false`.

---

## Documentation Index

- **AI-Agent Governance:** [AGENTS.md](AGENTS.md), [backend/AGENTS.md](backend/AGENTS.md), [frontend/AGENTS.md](frontend/AGENTS.md)
- **Architecture:** [System](docs/architecture/system-architecture.md) · [API](docs/architecture/api-design.md) · [Database](docs/architecture/database-design.md) · [ML Standards](docs/architecture/ml-architecture.md)
- **Features:** [Dataset Management (AML-021)](docs/features/dataset-management.md) · [Dataset Preview & Analysis (AML-022)](docs/features/dataset-preview-analysis.md) · [Exploratory Data Analysis (AML-030)](docs/features/exploratory-data-analysis.md) · [Data Preprocessing (AML-040)](docs/features/data-preprocessing.md) · [ML Experiments (AML-050)](docs/features/ml-experiment-configuration.md) · [Classification Training (AML-060)](docs/features/classification-training.md) · [Regression Training (AML-070)](docs/features/regression-training.md) · [Hyperparameter Optimization (AML-080)](docs/features/hyperparameter-optimization.md) · [Model Evaluation (AML-090)](docs/features/model-evaluation.md) · [Explainable AI (AML-100)](docs/features/explainable-ai.md)
- **Development:** [Team Workflow](docs/development/team-workflow.md) · [Coding Standards](docs/development/coding-standards.md) · [Testing Strategy](docs/development/testing-strategy.md) · [Definition of Done](docs/development/definition-of-done.md)
- **Security:** [Security Policy](SECURITY.md) · [Threat Model](docs/security/threat-model.md) · [Security Requirements](docs/security/security-requirements.md)
- **Project:** [Requirements](docs/project/requirements.md) · [Roadmap](docs/project/roadmap.md) · [Verified Status](docs/project/milestone-status.md)
- **Decisions:** [ADR-001](docs/decisions/ADR-001-modular-monolith.md) · [ADR-002](docs/decisions/ADR-002-runtime-versions.md) · [ADR-003](docs/decisions/ADR-003-storage-and-database-boundaries.md) · [ADR-004](docs/decisions/ADR-004-feature-based-collaboration.md) · [ADR-005](docs/decisions/ADR-005-eda-architecture-and-charts.md) · [ADR-006](docs/decisions/ADR-006-preprocessing-pipeline-architecture.md) · [ADR-007](docs/decisions/ADR-007-ml-experiment-and-splitting-architecture.md) · [ADR-008](docs/decisions/ADR-008-classification-training-architecture.md) · [ADR-009](docs/decisions/ADR-009-task-aware-regression-training-architecture.md) · [ADR-010](docs/decisions/ADR-010-hyperparameter-optimization-architecture.md) · [ADR-011](docs/decisions/ADR-011-unified-model-evaluation-architecture.md) · [ADR-012](docs/decisions/ADR-012-explainable-ai-architecture.md)

---

## Contributing & License

See [CONTRIBUTING.md](CONTRIBUTING.md) for branching, step-based commits, and PR guidelines. Licensed under the [MIT License](LICENSE).
