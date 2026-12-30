# ADR-005: Exploratory Data Analysis Architecture & Accessible SVG Charts

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

Milestone 3 (`AML-030`) introduces interactive Exploratory Data Analysis (descriptive statistics, univariate/bivariate charts, correlation heatmaps, missing-value exploration, outlier detection, target exploration, rule-based insights, and JSON/CSV report exports). We must keep statistical logic testable and framework-independent while choosing a maintainable, accessible, React 19-compatible visualization strategy with zero security vulnerabilities.

## Decision

1. **Modular pure-Python `backend/app/ml_engine/eda/` package:**
   - Separate focused modules (`common.py`, `descriptive.py`, `univariate.py`, `bivariate.py`, `correlation.py`, `missing_values.py`, `outliers.py`, `target.py`, `insights.py`, `exporter.py`) built strictly on `pandas` and `numpy` (zero new backend dependencies, zero FastAPI/SQLAlchemy imports).
   - Reuse Milestone 2's `DatasetAccessService` and `detect_detailed_column_type` / `analyze_dataset` rather than duplicating loader or storage logic.
   - Return structured, visualization-ready strict RFC 8259 JSON payloads (never server-rendered HTML) with explicit `SamplingMetadata` whenever deterministic sampling is applied.
2. **Dedicated app-scoped `EDACache` & `api/eda.py` router:**
   - Keep `api/eda.py` separate from `api/dataset_management.py` and `api/dataset_inspection.py`, mounted in `api/router.py`.
   - Use an in-process bounded LRU cache keyed by `(dataset_id, sha256_checksum, file_size_bytes, storage_key, operation, params_key)` with mandatory live DB/storage verification before any cache read (no Redis or external cache infrastructure).
3. **Zero-dependency interactive accessible SVG charts (`frontend/src/features/eda/charts/`):**
   - Evaluated third-party React charting libraries (`recharts`, `chart.js`, `plotly.js`). `recharts` lacks native box plots and correlation heatmaps and requires `ResizeObserver` shims in JSDOM; `plotly.js` adds several megabytes to the bundle.
   - Custom lightweight React + SVG chart components provide native histograms, bar/grouped/stacked bar charts, box plots, scatter plots, time-series line charts, correlation heatmaps, and missingness matrices with interactive hover/focus tooltips, ARIA attributes, non-color labels, tabular `<details>` alternatives, deterministic Vitest testing, and **0 additional npm packages or audit vulnerabilities**.

## Consequences

- **Positive:** Zero new Python or npm dependencies, 0 npm/pip vulnerabilities, fast builds, full native support for box plots and heatmaps, deterministic JSDOM tests, and clean separation of statistical calculations from HTTP/UI layers.
- **Negative:** Custom SVG charts require disciplined bounds/layout handling (mitigated by strict server-side payload caps and unit tests).
