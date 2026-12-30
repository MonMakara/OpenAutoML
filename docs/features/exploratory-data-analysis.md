# Exploratory Data Analysis & Interactive Visualization (`AML-030` / Milestone 3)

OpenAutoML provides a strictly **read-only** Exploratory Data Analysis (EDA) and interactive visualization workspace (`#/datasets/<dataset_id>/eda`) so users without programming experience can inspect and understand their tabular datasets before modeling.

---

## 1. Read-Only Guarantee & Statistical Conventions

- **No silent dataset modification:** EDA never alters stored files, imputes missing values, drops duplicates, removes outliers, encodes features, scales values, or resamples target classes.
- **Sample estimators:** Numerical variance and standard deviation use sample estimators (`ddof=1`, `N - 1` denominator). Skewness uses adjusted Fisher-Pearson `G1` (requires `>= 3` finite values); excess kurtosis uses Fisher's unbiased `G2` (requires `>= 4` finite values).
- **Missing & non-finite values:** Null values (`NaN`/`None`/`NaT`) are excluded from summary statistics. Non-finite numerical values (`+inf`/`-inf`) and non-null empty/whitespace strings are reported separately and never silently redefined as missing.
- **Strict RFC 8259 JSON:** Undefined statistics are explicitly represented as `null` alongside human-readable explanations—never raw `NaN` or `Infinity`.
- **Sampling disclosure:** Aggregate statistics (descriptive stats, correlations, missing counts, outlier counts) are exact over the loaded bounded dataset. Only visualization payloads exceeding interactive caps (scatter points `> 1000`, missingness matrix rows `> 100`) apply deterministic sampling (`seed=42`) with explicit `sampling` disclosure metadata.

---

## 2. Capabilities & Endpoints

All endpoints live under `backend/app/api/eda.py`, backed by `EDAService` (`backend/app/services/eda_service.py`) and pure framework-agnostic analytics under `backend/app/ml_engine/eda/`:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/datasets/{dataset_id}/eda/overview` | Extended dataset overview, column catalog, per-column descriptive statistics, and active limits |
| `POST` | `/api/datasets/{dataset_id}/eda/univariate` | Single-column histogram, box plot, category frequency bars, boolean breakdown, or datetime series |
| `POST` | `/api/datasets/{dataset_id}/eda/bivariate` | Numerical vs numerical (scatter + Pearson/Spearman), numerical vs categorical (grouped box/stats), categorical vs categorical (contingency + stacked/grouped bars), datetime vs numerical (time trend) |
| `POST` | `/api/datasets/{dataset_id}/eda/correlation` | Pearson or Spearman correlation matrix, pairwise valid counts, undefined-pair explanations, and heuristic high-correlation pairs |
| `POST` | `/api/datasets/{dataset_id}/eda/missing-values` | Per-column missingness/completeness, empty-string & non-finite counts, co-occurrence patterns, indicator correlations, and sampled missingness matrix |
| `POST` | `/api/datasets/{dataset_id}/eda/outliers` | IQR fences (default `1.5x`) and sample Z-score (default `|z| > 3.0`) candidate counts, bounds, skewness notes, and limitations |
| `POST` | `/api/datasets/{dataset_id}/eda/target` | Temporary read-only candidate target exploration: suggested task type (heuristic only), class distribution/imbalance or regression distribution/correlations, and appropriateness warnings |
| `POST` | `/api/datasets/{dataset_id}/eda/insights` | Deterministic, rule-based statistical observations distinguishing factual observations, heuristic warnings, and suggested investigations |
| `POST` | `/api/datasets/{dataset_id}/eda/export` | Downloadable JSON analysis report or formula-injection-protected CSV statistical summary (excludes raw dataset rows) |

---

## 3. Frontend Workspace & Visualizations

- **Entry point:** `#/datasets/<dataset_id>/eda` (linked via **Open EDA Workspace** from `DatasetDetailPage`).
- **8 accessible tabs:** `Overview`, `Distributions`, `Relationships`, `Correlation`, `Missing Values`, `Outliers`, `Target Exploration`, and `Insights`.
- **Reusable zero-dependency SVG charts (`frontend/src/features/eda/charts/`):**
  - `BarHistogramChart.jsx` (Histogram, Bar, Grouped Bar, Stacked Bar)
  - `BoxPlotChart.jsx` (Single & grouped box plots with whiskers and outlier samples)
  - `ScatterLineChart.jsx` (Scatter plots & time-series line charts with sampling banners)
  - `HeatmapChart.jsx` (Correlation heatmap displaying numeric values + color scale, and sampled missingness matrix)
- **Accessibility & safety:** Colorblind-friendly palette, hover/keyboard-focus tooltips (`aria-live="polite"`), expandable tabular `<details>` fallbacks, beginner statistical glossary (`GlossaryTip.jsx`), and strict plain-text rendering of all uploaded dataset labels/values.

---

## 4. Resource Bounds & Caching

- Bounded in-process LRU `EDACache` (default `128` entries) keyed by `(dataset_id, sha256_checksum, file_size_bytes, storage_key, operation, canonical_params)`, checked strictly **after** verifying live dataset existence and `ready` state in `DatasetAccessService`.
- Enforced parameter limits: histogram bins `2..100`, top categories `2..50`, grouped categories `2..30`, scatter points `10..5000` (default `1000`), correlation matrix `2..40` columns (default `25`), missingness matrix `1..200` rows × `1..30` columns, IQR multiplier `0.5..10.0`, Z-score threshold `1.0..10.0`.
