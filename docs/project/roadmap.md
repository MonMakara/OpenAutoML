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
- **Milestone 6 (Next — Version 0.3):**
  - Bounded asynchronous multi-model training (5 classifiers, 5 regressors + baselines), progress/status polling, and cancellation
  - Held-out evaluation metrics (Classification: Accuracy, Precision, Recall, F1, Confusion Matrix; Regression: MAE, MSE, RMSE, R²)
  - Frontend Training Progress & Model Comparison pages
- **Milestone 7 (Version 0.4):**
  - Best model selection, integrity-checked model export (`GET /api/models/{id}/download`), and validated prediction (`POST /api/models/{id}/predict`)
  - Frontend Model Download & Prediction page
- **Milestone 8 (Version 1.0):**
  - UI/UX polish and accessibility audit
  - End-to-end tests and Docker Compose support
  - Final documentation and release preparation
- **Post-v1.0 (Only When Justified):**
  - PostgreSQL migration, object storage backend, dedicated background job queue, and authenticated multi-user support.
