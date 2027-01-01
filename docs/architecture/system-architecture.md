# System Architecture

OpenAutoML uses a **modular monolith** architecture: one FastAPI backend service and one single-page React frontend with explicit internal module boundaries. This keeps local setup simple for beginners and small teams while preserving clean seams for future scaling and multi-developer collaboration.

---

## High-Level Layers

```text
Browser (React 19 + Vite 6)
   │  Shared HTTP transport: frontend/src/services/api.js
   │  Feature API clients:   datasetManagementApi.js | datasetInspectionApi.js | edaApi.js
   │                         preprocessingApi.js | experimentsApi.js | trainingApi.js
   │                         optimizationApi.js | evaluationApi.js | explainabilityApi.js
   │                         jobsApi.js
   ▼
FastAPI API Layer (backend/app/api/)
   │  router.py mounts independent routers:
   │    - health.py                 (M1)
   │    - dataset_management.py     (M2B / AML-021)
   │    - dataset_inspection.py     (M2C / AML-022)
   │    - eda.py                    (M3 / AML-030)
   │    - preprocessing.py          (M4 / AML-040)
   │    - experiments.py            (M5 / AML-050)
   │    - training.py               (M6–M7 / AML-060 & AML-070)
   │    - optimization.py           (M8 / AML-080)
   │    - evaluation.py             (M9 / AML-090)
   │    - explainability.py         (M10 / AML-100)
   │    - jobs.py                   (M11 / AML-110 — Job Management & System Telemetry)
   │  Shared DI: backend/app/api/dependencies.py
   │  Contracts: backend/app/schemas/ (common, dataset, eda, preprocessing, experiment, training, optimization, evaluation, explainability, job)
   ▼
Application Services & Unified Background Execution (backend/app/services/ + backend/app/jobs/)
   │  DatasetAccessService, DatasetManagementService, DatasetInspectionService,
   │  EDAService, PreprocessingService, ExperimentService, ClassificationTrainingService,
   │  OptimizationService, EvaluationService, ExplainabilityService, JobManagementService
   │  Unified Runtime:  UnifiedJobRuntime (backend/app/services/unified_job_runtime.py)
   │                    -> PersistentJobQueue, ResourceAwareJobScheduler, UnifiedWorkerManager,
   │                       ResourceManager, SystemTelemetryCollector, HeartbeatOwnershipService,
   │                       JobCancellationService, TimeoutEnforcer, RetryPolicyEngine,
   │                       StartupRecoveryCoordinator, GracefulShutdownCoordinator,
   │                       JobDependencyManager, JobObservabilityService,
   │                       ExecutionSettingsManager, JobStorageMaintenanceService
   │  Domain adapters:  TrainingJobManager -> training_worker.py
   │                    OptimizationJobManager -> optimization_worker.py
   │                    EvaluationJobManager -> evaluation_worker.py
   │                    ExplainabilityJobManager -> explainability_worker.py
   │                    job_task_worker.py (refit & report_generation)
   │  Managed stores:   SplitManifestStore, TrainingArtifactStore
   ├──► Repositories (backend/app/repositories/) -> SQLAlchemy 2.x + Alembic 0001–0008 (SQLite)
   ├──► Storage Gateway (backend/app/core/storage.py) -> Local filesystem (storage/)
   └──► ML Engine (backend/app/ml_engine/) -> Web- & DB-agnostic pandas/NumPy/scikit-learn
          ├── dataset_loader.py & dataset_analyzer.py  (M1–M2)
          ├── eda/                                     (M3)
          ├── preprocessing/                           (M4)
          ├── experiments/                             (M5)
          ├── training/ (shared core + classification/ + regression/) (M6–M7)
          ├── optimization/ (grid, random, optional Optuna, pruning, early stopping) (M8)
          ├── evaluation/ (unified cls/reg diagnostics, held-out, compare, reports) (M9)
          └── explainability/ (native, linear, perm, opt SHAP/LIME, PDP, ICE, reports) (M10)
```

---

## Implemented vs. Planned Components

| Layer / Module | Path | Status | Responsibility |
| --- | --- | --- | --- |
| Frontend UI & Clients | `frontend/src/` | **Implemented (M1–M11)** | Dashboard, Dataset Management & Detail, 8-section EDA Workspace + SVG charts, Preprocessing Workspace, 10-step Experiment Setup Wizard, Supervised Model Selection, Live Training Monitor, Classification & Regression Results, Residual Diagnostic Charts, Unified Training History, Hyperparameter Optimization Setup/Monitor/Charts/Results/History, Model Evaluation Workspace/Dashboards/Comparison/Final Review/History, Explainable AI Workspace + 6 SVG Charts (`#/explainability`), and Unified Job Center (`#/jobs`), System Resources Dashboard (`#/system/resources`), and Job Detail Monitor (`#/jobs/<id>`). |
| FastAPI App & Router Registry | `backend/app/main.py`, `api/router.py`, `api/dependencies.py` | **Implemented (M1–M11)** | App factory, CORS, lifespan + unified startup recovery & graceful shutdown (`UnifiedJobRuntime`), `RequestValidationError` non-finite JSON sanitizer, `ServiceError` + 500 handlers, DI, router mounting. |
| Dataset APIs & Services | `api/dataset_*.py`, `services/dataset_*.py` | **Implemented (M2)** | Streaming upload, CRUD, rename, original download, safe delete, bounded preview, profiling, and bounded LRU `AnalysisCache`. |
| EDA API, Service & Engine | `api/eda.py`, `services/eda_service.py`, `ml_engine/eda/` | **Implemented (M3)** | Read-only descriptive stats, univariate/bivariate/correlation/missingness/outlier/target/insight analysis, bounded `EDACache`, and JSON/formula-safe CSV export. |
| Preprocessing API, Service & Engine | `api/preprocessing.py`, `services/preprocessing_service.py`, `ml_engine/preprocessing/` | **Implemented (M4)** | Leakage-safe 3-stage `TabularPreprocessor`, recommendations, isolated previews, versioned config persistence, and JSON portability. |
| Experiment & Split API, Service & Engine | `api/experiments.py`, `services/experiment_service.py`, `ml_engine/experiments/` | **Implemented (M5)** | Problem recommendations, target/feature validation, 2-way/3-way random/stratified/group/chronological splits, SHA-256 `SplitManifestStore`, CV/metrics/imbalance/resource registries, readiness checks, and immutable snapshots. |
| Supervised Training API, Workers & Engine | `api/training.py`, `services/training_*.py`, `ml_engine/training/` | **Implemented (M6–M7)** | Shared registry (11 core + 3 optional classifiers; 14 core + 3 optional regressors), allowlisted factory, leakage-safe pipelines, training-only imbalance resampling & optional target transforms, 20 hand-verified metrics, shared CV, isolated subprocess worker, validation residual diagnostics, development-only refit, and SHA-256 `TrainingArtifactStore`. |
| Hyperparameter Optimization API, Worker & Engine | `api/optimization.py`, `services/optimization_*.py`, `ml_engine/optimization/` | **Implemented (M8)** | Validated search spaces, bounded Grid Search, seeded Random Search, optional Optuna TPE, cached fold trial executor, inner-split early stopping, fold-step pruning, resource budgets/profiles, direction-aware ranking & non-causal importance, continuation resume, dev-only refit, and formula-safe JSON/CSV portability. |
| Model Evaluation API, Worker & Engine | `api/evaluation.py`, `services/evaluation_*.py`, `ml_engine/evaluation/` | **Implemented (M9)** | Unified classification & regression evaluation, evaluation source governance, zero-refit artifact predictions, controlled immutable held-out evaluation with reuse tracking, confusion matrices, OvR ROC/PR, calibration, vectorized dev-only threshold analysis, redacted errors, 10 original-unit regression metrics, full-data residual & advanced diagnostics, generalization/uncertainty/baseline analyses, strict cross-run model comparison, evidence-based insights, isolated subprocess worker, and 4-format JSON/CSV/HTML/Markdown reports. |
| Explainable AI API, Worker & Engine | `api/explainability.py`, `services/explainability_*.py`, `ml_engine/explainability/` | **Implemented (M10)** | Authoritative 7-method capability registry, zero-refit artifact context, leakage-safe split data selection, dual feature lineage, model-native importance, linear coefficients, permutation importance, optional runtime-discovered SHAP & LIME, 1D/2D PDP, ICE/c-ICE, M9 evaluation alignment, isolated subprocess worker, and standalone + combined 4-format reports. |
| Unified Job Execution & System Telemetry | `backend/app/jobs/`, `services/unified_job_runtime.py`, `api/jobs.py` | **Implemented (M11)** | Durable SQLite queue & single-scheduler lease, resource-aware priority & anti-starvation scheduling, allowlisted process-group workers with `/proc` PID guards, fencing-token heartbeats, safe cancellation, fenced timeout enforcement, workload-aware retries, capability-honest resume, idempotent startup recovery, graceful shutdown, validated dependency DAG, redacted logs/events, live local execution settings, reference-aware storage maintenance, and 15 Job/System REST endpoints. |
| Configuration, Database & Storage | `core/config.py`, `core/database.py`, `core/storage.py`, `alembic/` | **Implemented (M1–M11)** | Environment-driven `Settings`, SQLite WAL/FK PRAGMAs, Alembic migrations `0001`–`0008`, UUID4 `LocalStorageService` with containment/symlink/quota guards. |
| Export & Prediction Serving | `ml_engine/`, `services/`, `api/` | **Planned (M12+)** | External model download (`GET /api/models/{id}/download`), single/batch predictions (`POST /api/models/{id}/predict`), and Docker Compose packaging. |

---

## Non-Negotiable Architectural Rules

1. **API routes stay thin:** `app/api/` validates HTTP input/output and delegates business logic to `app/services/`.
2. **Database queries stay in repositories:** Never put SQLAlchemy queries inside `app/api/` or `app/ml_engine/`.
3. **Services own transactions:** Repositories flush; application services commit/rollback.
4. **ML engine stays independent:** `app/ml_engine/` must never import `fastapi`, `starlette`, `sqlalchemy`, `pickle`, `joblib`, or `subprocess`.
5. **Storage goes through `StorageService`:** Never build paths from user filenames or return internal `storage_key` or absolute OS paths in API responses.
6. **Frontend centralizes network calls:** Components call backend APIs exclusively through `frontend/src/services/`.
7. **Lifecycle & Registry Domain Purity (`ADR-015`):** `backend/app/lifecycle/` encapsulates experiment lifecycle management, dataset/configuration versioning, centralized model registry, model cards, provenance lineage DAGs, environment snapshots, manifests, controlled reproductions, safe exports/imports, and reference-aware deletion without importing FastAPI, Starlette, `pickle`, `joblib`, or `subprocess`, delegating background execution exclusively to Milestone 11's `UnifiedJobRuntime`.
8. **Inference & Model Export Domain Purity (`ADR-016`):** `backend/app/inference/` encapsulates registered model resolution, bounded SHA-256-checked artifact caching, schema derivation, input validation, zero-refit classification/regression prediction, advisory input warnings, M10 XAI local explanations, chunked batch inference, formula-safe result exports, portable ZIP/Python/metadata/optional-ONNX exports, parity verification, and example generation without importing FastAPI, Starlette, `subprocess`, `pickle`, `eval`, or `exec`, delegating background batch prediction and export execution exclusively to Milestone 11's `UnifiedJobRuntime` via allowlisted `job_task_worker.py`.
