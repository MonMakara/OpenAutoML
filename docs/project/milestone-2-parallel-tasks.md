# Milestone 2 Parallel Development Tasks (AML-021 & AML-022)

Milestone 2A (`AML-020`) established the shared database, storage, Pydantic contracts, service exceptions, FastAPI dependency injection, and independent router entry points so **two developers (with independent AI agents)** can implement Milestone 2 in parallel without merge conflicts.

---

## Frozen / Stable Shared Interfaces During Parallel Work

Both developers **must treat the following interfaces as stable contracts** while working on `AML-021` and `AML-022`. If a change is truly needed, coordinate and merge it separately first:

- `backend/app/core/config.py`, `backend/app/core/database.py`, `backend/app/core/storage.py`
- `backend/app/models/dataset.py` and `backend/alembic/versions/0001_create_datasets_table.py`
- `backend/app/repositories/dataset_repository.py`
- `backend/app/schemas/common.py` and `backend/app/schemas/dataset.py`
- `backend/app/services/exceptions.py` and `backend/app/services/dataset_access.py`
- `backend/app/api/dependencies.py`, `backend/app/api/router.py`, and `backend/app/main.py`
- `backend/app/ml_engine/dataset_loader.py` and `backend/app/ml_engine/dataset_analyzer.py`
- `frontend/src/services/api.js` (shared `apiRequest` helper)

---

## Task AML-021 — Dataset Upload and Lifecycle Management

- **Suggested Owner:** Developer 1
- **Suggested Branch:** `feature/aml-021-dataset-upload-lifecycle`
- **Dependencies:** `AML-020` (completed)

### Requirements
1. Implement `backend/app/services/dataset_management_service.py`:
   - `upload_dataset(...)`: validate extension (`.csv`/`.xlsx`), sanitize `original_filename` & default `display_name`, stream file into `LocalStorageService.save_stream("datasets", ...)`, validate/parse via `load_dataset()` to obtain `row_count` and `column_count`, insert `Dataset` (`status=ready`) inside a DB transaction, and remove the stored file in cleanup if validation or DB commit fails.
   - `list_datasets(...)`: bounded pagination via `DatasetRepository.list_datasets(...)` returning `DatasetListResponse`.
   - `get_dataset(...)`: fetch via `DatasetAccessService.get_dataset_or_raise(...)`.
   - `update_dataset(...)`: rename `display_name` via `DatasetRepository.update(...)` and commit.
   - `delete_dataset(...)`: delete DB record and backing file safely (consistent error handling if file delete fails).
   - `prepare_download(...)`: validate `ready` dataset via `DatasetAccessService.get_ready_dataset_path(...)` and return stream/path + sanitized download filename.
2. Implement routes inside the pre-registered `backend/app/api/dataset_management.py`:
   - `POST /api/datasets/upload` (`201`)
   - `GET /api/datasets` (`200`)
   - `GET /api/datasets/{dataset_id}` (`200`)
   - `PATCH /api/datasets/{dataset_id}` (`200`)
   - `DELETE /api/datasets/{dataset_id}` (`200`)
   - `GET /api/datasets/{dataset_id}/download` (`200`)
3. Implement frontend upload & dataset management feature:
   - `frontend/src/services/datasetManagementApi.js` (uses `apiRequest` / `FormData` upload)
   - `frontend/src/features/dataset-management/` (Upload form, Dataset list, Rename, Delete, Download controls with loading/empty/error states and accessible controls)

### Acceptance Criteria
- Valid CSV and XLSX uploads return `201` with `DatasetUploadResponse` (`row_count`, `column_count`, `sha256_checksum`, `status: "ready"`, and NO `storage_key` or OS path).
- Invalid extension (`415`), oversized file (`413`), malformed/unsafe/empty dataset (`422`), and missing ID (`404`) return `ErrorResponse` and leave zero orphaned files in `storage/datasets/` or `storage/temporary/`.
- List pagination respects `limit` (`1..100`), `offset >= 0`, `status` filter, and `has_more`.
- Rename updates `display_name` and `updated_at`; delete removes both DB record and stored file.
- Download sets `Content-Disposition: attachment` with sanitized filename and `X-Content-Type-Options: nosniff`.
- All backend (`ruff`, `pytest`) and frontend (`eslint`, `vite build`) checks pass.

### Expected Files & Modules
- Backend: `backend/app/services/dataset_management_service.py`, `backend/app/api/dataset_management.py`, `backend/tests/test_dataset_management_api.py`
- Frontend: `frontend/src/services/datasetManagementApi.js`, `frontend/src/features/dataset-management/*`

### Security Requirements
- Never buffer unbounded uploads in memory; stream directly through `LocalStorageService.save_stream()`.
- Always clean up files on validation or commit failure.
- Never trust client MIME type alone; rely on extension + `load_dataset()` structural/archive validation.
- Never leak `storage_key` or absolute OS paths in JSON or headers.

### Conflict Risk
- **Low:** Backend router is already mounted in `api/router.py`; only coordinate top-level page wiring in `frontend/src/App.jsx` (and global CSS if needed) with `AML-022`.

---

## Task AML-022 — Dataset Preview and Analysis

- **Suggested Owner:** Developer 2
- **Suggested Branch:** `feature/aml-022-dataset-preview-analysis`
- **Dependencies:** `AML-020` (completed). Independent of `AML-021` for backend tests (tests seed DB + `LocalStorageService` fixtures directly using `DatasetRepository` and `LocalStorageService`).

### Requirements
1. Implement `backend/app/services/dataset_inspection_service.py`:
   - `get_preview(dataset_id, *, rows=10, offset=0) -> DatasetPreviewResponse`: load validated DataFrame via `DatasetAccessService.load_ready_dataframe(dataset_id)` and format via `get_dataset_preview(df, num_rows=rows, offset=offset)`.
   - `get_analysis(dataset_id) -> DatasetAnalysisResponse`: load validated DataFrame via `DatasetAccessService.load_ready_dataframe(dataset_id)` and analyze via `analyze_dataset(df)`.
2. Implement routes inside the pre-registered `backend/app/api/dataset_inspection.py`:
   - `GET /api/datasets/{dataset_id}/preview` (`200`)
   - `GET /api/datasets/{dataset_id}/analysis` (`200`)
3. Implement frontend preview & analysis inspection feature:
   - `frontend/src/services/datasetInspectionApi.js` (uses `apiRequest` with `AbortController` support)
   - `frontend/src/features/dataset-inspection/` (Dataset preview table with row-limit/offset controls, dataset overview cards for rows/columns/missing/duplicates, numerical vs. categorical badges, per-column summary stats table)

### Acceptance Criteria
- Preview returns `DatasetPreviewResponse` obeying `1 <= rows <= 100` and `offset >= 0`, serializing `NaN`, `±inf`, dates, decimals, and unknown objects as valid RFC 8259 JSON.
- Analysis returns `DatasetAnalysisResponse` with accurate `row_count`, `column_count`, `duplicate_row_count`, `total_missing_values`, `numerical_columns`, `categorical_columns`, and per-column summaries.
- Invalid UUID returns `422` (`INVALID_DATASET_ID`), unknown ID returns `404` (`DATASET_NOT_FOUND`), non-ready dataset returns `409` (`DATASET_NOT_READY`), missing backing file returns `500` (`DATASET_STORAGE_MISSING` with no OS path).
- Frontend renders untrusted dataset cells safely as plain text (no `dangerouslySetInnerHTML`) with explicit loading, empty, and error states.
- All backend (`ruff`, `pytest`) and frontend (`eslint`, `vite build`) checks pass.

### Expected Files & Modules
- Backend: `backend/app/services/dataset_inspection_service.py`, `backend/app/api/dataset_inspection.py`, `backend/tests/test_dataset_inspection_api.py`
- Frontend: `frontend/src/services/datasetInspectionApi.js`, `frontend/src/features/dataset-inspection/*`

### Security Requirements
- Access datasets exclusively through `DatasetAccessService` (never bypass `LocalStorageService` or read arbitrary paths).
- Enforce strict `rows <= 100` cap to prevent response-size DoS.
- Never render raw dataset values via `dangerouslySetInnerHTML`.

### Conflict Risk
- **Low:** Backend router is already mounted in `api/router.py`; coordinate only top-level navigation integration in `frontend/src/App.jsx` after both features are ready.
