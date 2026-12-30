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

## Milestone 3 (`AML-030`) — Exploratory Data Analysis & Interactive Visualization (Verified Locally — Pending Merge to `main`)

- Pure read-only EDA package (`backend/app/ml_engine/eda/`): extended descriptive statistics, univariate distributions, bivariate relationships, Pearson/Spearman correlation matrices, missing value exploration & co-occurrence patterns, IQR/Z-score outlier detection, candidate target exploration, deterministic rule-based insights, and JSON/formula-safe CSV report export — **Verified locally**
- 9 bounded EDA REST endpoints (`backend/app/api/eda.py`) with strict Pydantic schemas (`backend/app/schemas/eda.py`) and content-keyed bounded LRU `EDACache` (`backend/app/services/eda_service.py`) — **Verified locally**
- Interactive 8-section frontend EDA workspace (`#/datasets/<dataset_id>/eda`) with reusable zero-dependency accessible SVG charts (`BarHistogramChart`, `BoxPlotChart`, `ScatterLineChart`, `HeatmapChart`), beginner glossary (`GlossaryTip`), and JSON/CSV export actions — **Verified locally**
- Full Milestone 3 validation passed locally: **124 backend tests**, **22 frontend tests**, Ruff, ESLint, Vite production build, `pip check`, zero new Python/npm dependencies, and measured sub-50ms compute timings on 10,000-row datasets — **Verified locally** (awaiting human authorization to merge `feature/aml-030-exploratory-data-analysis` into `main`).
- See [docs/features/exploratory-data-analysis.md](../features/exploratory-data-analysis.md) and [ADR-005](../decisions/ADR-005-eda-architecture-and-charts.md).

## Future Milestones (Not Yet Implemented)

- Remote GitHub push & branch protection rules (requires human action)
- Milestone 4 (v0.2): Experiment configuration, explicit target confirmation, leak-free Scikit-learn preprocessing pipelines
- Milestone 5 (v0.3): Multi-model training, evaluation metrics, model comparison
- Milestone 6 (v0.4): Best model selection, model export, single/batch predictions
- Milestone 7 (v1.0): Polish, full browser E2E tests, Docker Compose packaging
