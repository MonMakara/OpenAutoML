# Dataset Preview and Basic Analysis (`AML-022`)

This document describes the dataset preview and basic profiling feature implemented in Milestone 2C (`AML-022`).

---

## Backend Endpoints Implemented

Mounted via `backend/app/api/dataset_inspection.py` and backed by `backend/app/services/dataset_inspection_service.py`:

| Method | Path | Query Params | Response |
| --- | --- | --- | --- |
| `GET` | `/api/datasets/{dataset_id}/preview` | `page` (`>= 1`), `page_size` (`1..100`, default `10`), or legacy `rows` (`1..100`) & `offset` (`>= 0`) | `DatasetPreviewResponse` (`columns`, `column_dtypes`, `rows`, `page`, `page_size`, `offset`, `total_rows`, `total_pages`, `preview_rows`, `has_previous`, `has_next`) |
| `GET` | `/api/datasets/{dataset_id}/analysis` | None | `DatasetAnalysisResponse` (overview metadata, inferred column types, missingness, duplicates, numerical statistics, observational quality indicators, and methodology notes) |

All endpoints enforce UUID validation (`422`), dataset existence (`404`), `ready` status (`409`), storage containment (`500 DATASET_STORAGE_MISSING` without leaking OS paths), and configured parser limits (`422 DATASET_VALIDATION_ERROR`).

---

## Profiling Semantics & Limitations

- **Read-only & exact:** All metrics are exact over the loaded bounded dataset. No sampling, imputation, outlier removal, scaling, or encoding is performed, and the loaded DataFrame is never mutated.
- **Type inference (`detected_type`):** Heuristic classification into `numerical`, `categorical`, `boolean`, `datetime`, `text`, or `unknown` (e.g., mixed scalar types or all-missing non-numeric columns). Always treated as an inference for user confirmation.
- **Denominators:**
  - Column `missing_percentage` = `(missing_count / row_count) * 100`
  - Dataset `total_missing_percentage` = `(total_missing_values / (row_count * column_count)) * 100`
  - Dataset `duplicate_row_percentage` = `(duplicate_row_count / row_count) * 100`
  - Column `unique_percentage` = `(unique_count / non_null_count) * 100`
- **Numerical statistics:** Computed strictly over finite non-null values (`np.isfinite`). `std` uses sample standard deviation (`ddof=1`) and returns `null` when fewer than 2 finite values exist. `q1` and `q3` are exact 25th and 75th percentiles.
- **Strict JSON serialization:** `NaN`, `NaT`, `pd.NA`, and `±Infinity` serialize to `null`; dates/timestamps serialize as ISO-8601 strings; finite `Decimal` converts to `float`; `bytes` decodes UTF-8 with replacement; unknown objects fall back to `str(value)`.
- **Unsupported structures:** Multi-sheet Excel workbooks load only the first worksheet; merged Excel cells and multi-row header blocks are not specially unmerged; unhashable nested objects (lists/dicts) are safely profiled as `unknown`.

---

## In-Process Caching & Invalidation

`DatasetInspectionService` uses an app-scoped bounded `AnalysisCache` (`max_entries=16`, thread-safe `OrderedDict` LRU, zero external infrastructure) keyed by `(dataset_id, sha256_checksum, file_size_bytes, storage_key)`.

- Before checking the cache, `get_analysis()` **always** calls `DatasetAccessService.get_ready_dataset_path(dataset_id)` to verify live DB existence, `ready` status, and file presence.
- Renaming a dataset reflects the updated `display_name` immediately while reusing cached profiling metrics for unchanged bytes.
- Deleting or transitioning a dataset away from `ready` immediately prevents cache hits (`404` / `409`).

---

## Frontend Workspace

- Route `#/datasets/<dataset_id>` in `frontend/src/App.jsx` opens `DatasetDetailPage.jsx`.
- Tabs: **Overview**, **Data Preview** (`DatasetPreviewTable.jsx`), **Columns**, **Data Quality** (`DatasetQualityView.jsx`), and **Statistics** (`DatasetStatisticsView.jsx`).
- Preview fetches only the active page (`10`, `25`, `50`, or `100` rows), displays missing pills and expandable long values, and renders all dataset cells strictly as escaped plain text (never `dangerouslySetInnerHTML`).
- Data Quality highlights missingness bars, type shares, duplicates, and observational flags without classifying every observation as an error or inventing an opaque quality score.
