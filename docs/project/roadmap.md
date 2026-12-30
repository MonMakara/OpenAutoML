# Development Roadmap

OpenAutoML is built incrementally in verified milestones:

- **Milestone 1 (Completed):** Project initialization, FastAPI skeleton, initial CSV/XLSX loader & analyzer, initial React + Vite scaffold, 16 backend unit tests.
- **Milestone 1.1 (Current — Completed):** Foundation hardening (environment config, `LocalStorageService`, XLSX/CSV security guards, duplicate-header & non-finite JSON fixes), AI governance (`AGENTS.md`), GitHub templates, Ruff/ESLint/CI quality gates, initial threat model, and ADRs.
- **Milestone 2 (Version 0.1 — Next):**
  - SQLite + SQLAlchemy setup (`datasets` table)
  - Streaming validated dataset upload (`POST /api/datasets/upload`), metadata (`GET /api/datasets/{id}`), preview (`GET /api/datasets/{id}/preview`), analysis (`GET /api/datasets/{id}/analysis`), and delete (`DELETE /api/datasets/{id}`)
  - Frontend Dataset Upload, Dataset Preview, and Dataset Analysis pages
- **Milestone 3 (Version 0.2):**
  - Experiment configuration (`POST /api/experiments`), target column selection, problem type (`classification` / `regression`)
  - Leak-free `scikit-learn` `Pipeline` + `ColumnTransformer` preprocessing module
  - Frontend Experiment Configuration page
- **Milestone 4 (Version 0.3):**
  - Bounded asynchronous multi-model training (5 classifiers, 5 regressors + baselines), progress/status polling, and cancellation
  - Held-out evaluation metrics (Classification: Accuracy, Precision, Recall, F1, Confusion Matrix; Regression: MAE, MSE, RMSE, R²)
  - Frontend Training Progress & Model Comparison pages
- **Milestone 5 (Version 0.4):**
  - Best model selection, integrity-checked model export (`GET /api/models/{id}/download`), and validated prediction (`POST /api/models/{id}/predict`)
  - Formula-injection-safe report export
  - Frontend Model Download & Prediction page
- **Milestone 6 (Version 1.0):**
  - UI/UX polish and accessibility audit
  - End-to-end tests and Docker Compose support
  - Final documentation and release preparation
- **Post-v1.0 (Only When Justified):**
  - PostgreSQL migration, object storage backend, dedicated background job queue, and authenticated multi-user support.
