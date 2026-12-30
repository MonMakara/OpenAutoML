# Dataset Upload and Lifecycle Management (`AML-021`)

This document describes the dataset upload and lifecycle management feature implemented in Milestone 2B (`AML-021`).

---

## Backend Endpoints Implemented

Mounted via `backend/app/api/dataset_management.py` and backed by `backend/app/services/dataset_management_service.py`:

| Method | Path | Status | Behavior |
| --- | --- | --- | --- |
| `POST` | `/api/datasets/upload` | `201 Created` | Validates `.csv`/`.xlsx` upload incrementally via `LocalStorageService.save_stream()` and `load_dataset()`, computes SHA-256, extracts `row_count`/`column_count`, and commits metadata. Cleans up stored files on any failure. |
| `GET` | `/api/datasets` | `200 OK` | Returns deterministically ordered (`created_at DESC, id DESC`), bounded (`1 <= limit <= 100`, `offset >= 0`) pages with optional `status` filter. |
| `GET` | `/api/datasets/{dataset_id}` | `200 OK` | Returns `DatasetMetadataResponse` (excludes `storage_key` and OS paths). Returns `422` for invalid UUID and `404` if missing. |
| `PATCH` | `/api/datasets/{dataset_id}` | `200 OK` | Updates `display_name` (1–120 chars, forbids path separators/`..`/control chars) while preserving `storage_key` and `original_filename`. |
| `GET` | `/api/datasets/{dataset_id}/download` | `200 OK` | Streams unmodified original file bytes using trusted `storage_key` with `Content-Disposition: attachment`, `X-Content-Type-Options: nosniff`, and `Cache-Control: no-store`. |
| `DELETE` | `/api/datasets/{dataset_id}` | `200 OK` | Transitions record to `deleting`, removes the stored file via `LocalStorageService.delete_file()`, then deletes the DB row. Handles missing backing files cleanly and preserves `deleting` status on storage deletion failure for safe retry. |

---

## Original Download Security Note (Spreadsheet Formulas)

`GET /api/datasets/{dataset_id}/download` intentionally preserves the original uploaded file bytes bit-for-bit rather than silently mutating user data.

- If an untrusted CSV or XLSX file originally contained spreadsheet formulas (e.g., cells beginning with `=`, `+`, `-`, `@`), opening the downloaded file directly in Excel or LibreOffice Calc may trigger formula evaluation.
- Future generated report/prediction CSV exports (Milestones 4–5) will apply formula-injection neutralization separately, while original dataset downloads remain faithful to the uploaded source file.

---

## Frontend Feature Modules

- **API client:** `frontend/src/services/datasetManagementApi.js`
  - Uses `XMLHttpRequest` (`xhr.upload.onprogress`) so upload progress reflects actual browser-measured bytes only when `lengthComputable` is true (never fabricated).
  - Uses shared `apiRequest()` from `frontend/src/services/api.js` for listing, metadata, rename, and delete.
- **UI components (`frontend/src/features/dataset-management/`):**
  - `DatasetUploadCard.jsx`: Drag-and-drop, file chooser, format/size guidance, optional display name, duplicate-submit prevention, measurable upload progress, server validation/processing state, success summary, and error retry.
  - `DatasetListCard.jsx`: Responsive table displaying name, format, size, rows, columns, upload timestamp, status badge, pagination, inline rename, original download link, delete confirmation, and **Open Dataset** link pointing to `#/datasets/<dataset_id>` (shared integration route for `AML-022`).
  - `DatasetManagementSection.jsx`: Connects upload completion to live dataset list refresh on `DashboardPage.jsx`.

---

## Verification Commands

```bash
# Backend (from backend/ with .venv activated)
ruff check .
ruff format --check .
pytest -v
pip check

# Frontend (from frontend/)
npm test
npm run lint
npm run build
npm audit --audit-level=high
```
