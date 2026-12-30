# Development Roadmap

OpenAutoML is built incrementally in verified milestones:

- **Milestone 1 (Completed):** Project initialization, FastAPI skeleton, initial CSV/XLSX loader & analyzer, initial React + Vite scaffold, 16 backend unit tests.
- **Milestone 1.1 (Completed):** Foundation hardening (environment config, `LocalStorageService`, XLSX/CSV security guards, duplicate-header & non-finite JSON fixes), AI governance (`AGENTS.md`), GitHub templates, Ruff/ESLint/CI quality gates, initial threat model, and ADRs.
- **Milestone 2 (Completed — Version 0.1):**
  - SQLite + SQLAlchemy + Alembic setup (`datasets` table)
  - Streaming validated dataset upload (`POST /api/datasets/upload`), metadata (`GET /api/datasets/{id}`), rename (`PATCH`), download, delete (`DELETE`), bounded paginated preview (`GET /api/datasets/{id}/preview`), and basic profiling (`GET /api/datasets/{id}/analysis`)
  - Frontend Dataset Upload, Dataset Management, and Dataset Detail pages
- **Milestone 3 (Completed — EDA & Interactive Visualization):**
  - Pure read-only EDA engine (extended descriptive stats, univariate, bivariate, correlation matrix, missingness exploration, IQR/Z-score outliers, candidate target exploration, deterministic rule-based insights, JSON & formula-safe CSV export)
  - 9 bounded EDA REST endpoints with content-keyed LRU caching
  - Interactive 8-section frontend EDA workspace (`#/datasets/<dataset_id>/eda`) with accessible custom SVG charts and beginner statistical glossary
- **Milestone 4 (Completed Locally — Data Preprocessing & Feature Engineering):**
  - Leak-free scikit-learn preprocessing engine (`TabularPreprocessor`), declarative JSON configuration schemas, missing/duplicate/outlier handling, One-Hot & Ordinal encoding, scalers, domain-validated transformations, column management, bounded feature engineering, automatic recommendations, isolated before-and-after previews, and safe JSON import/export
  - SQLite persistence (`preprocessing_configurations`, Alembic migration `0002`) and 12 Preprocessing REST API endpoints
  - Frontend Preprocessing Workspace (`#/datasets/<dataset_id>/preprocessing`) with Automatic Mode, Manual Step Builder, Visual Pipeline, and Comparison Preview
- **Milestone 5 (Completed Locally — ML Problem Configuration & Reproducible Data Splitting):**
  - Pure leakage-safe experiment configuration & splitting engine (`problem_detection`, `target_validation`, `feature_validation`, `preparation_boundaries`, 2-way/3-way random/stratified/group/chronological splits, `split_quality`, 7 CV strategies, 5 config-only imbalance strategies, 17 task-aware metrics, local resource profiles, and readiness validation)
  - SQLite persistence (`experiments`, `dataset_splits`, `experiment_snapshots`, Alembic migration `0003`), SHA-256-verified compact JSON split manifests (`SplitManifestStore`), and 18 Experiment & Catalog REST API endpoints
  - Frontend Experiment Management Workspace (`#/experiments`) and 10-step Guided ML Setup Wizard (`#/experiments/new`, `#/experiments/<id>`)
- **Milestone 6 (Completed Locally — Classification Training Engine):**
  - Shared `training/` core + classification specialization (11 core + 3 optional classifiers, strict hyperparameter validation, allowlisted factory, leakage-safe M4 pipeline integration, label management, training-only imbalance resampling, classification metrics, `DummyClassifier` baselines, shared-fold CV, multi-model runner, direction-aware ranking & dev-only refit)
  - SQLite persistence (`training_runs`, `training_candidates`, `training_artifacts`, Alembic migration `0004`), isolated local subprocess execution with cancellation & startup recovery, SHA-256-verified internal artifacts, and 10 Classification Training REST API endpoints
  - Frontend Model Selection (`#/training/new`), Live Monitoring & Classification Results (`#/training/<run_id>`), and Training Run History (`#/training`)
- **Milestone 7 (Completed Locally — Regression Training Engine):**
  - Task-aware supervised training engine + regression specialization (14 core + 3 optional regressors, validated regressor hyperparameters & optional training-only target transforms, unified allowlisted factory, numerical target validation, leakage-safe `RegressionTrainingPipeline`, 10 regression metrics including SMAPE/MSLE/RMSLE, `DummyRegressor` baselines, non-stratified CV, multi-model runner & dispatcher, direction-aware ranking & dev-only refit, bounded validation residual diagnostics)
  - Shared persistence (reusing Migration `0004`) with `problem_type`/`status` filtering, task-aware subprocess worker, SHA-256-verified regression artifacts, and `GET /api/ml/regression/models`
  - Frontend task-aware Model Selection, Regression Results Dashboard, Regression Validation Residual Diagnostic Charts, and Unified Supervised Training History
- **Milestone 8+ (Next — Tuning, Final Evaluation, Export, Prediction & v1.0):**
  - Hyperparameter search, comprehensive held-out final test evaluation, integrity-checked model export (`GET /api/models/{id}/download`), validated predictions (`POST /api/models/{id}/predict`), UI/UX polish, full browser E2E tests, and Docker Compose support
- **Post-v1.0 (Only When Justified):**
  - PostgreSQL migration, object storage backend, dedicated background job queue, and authenticated multi-user support.
