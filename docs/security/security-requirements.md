# Security Requirements

This checklist tracks concrete security requirements across OpenAutoML milestones.

## Implemented (Milestones 1.1 & 2A / AML-020)

- [x] Environment-driven configuration with safe defaults (`backend/app/core/config.py`, `.env.example`), including `OPENAUTOML_DATABASE_URL` and `OPENAUTOML_MAX_TOTAL_STORAGE_MB`.
- [x] Production mode blocks `OPENAUTOML_DEBUG=true`.
- [x] Restrictive CORS defaults (`allow_credentials=False`, explicit methods and headers).
- [x] Consistent `ServiceError` + generic HTTP 500 JSON error responses without stack trace or OS path leakage.
- [x] Parameterized SQLAlchemy 2.x ORM queries and repository boundary (`backend/app/repositories/dataset_repository.py`); SQLite `foreign_keys=ON`, `busy_timeout`, and WAL mode.
- [x] Containment-enforced `LocalStorageService` (`backend/app/core/storage.py`):
  - Random UUID4 storage keys (original filenames sanitized for display metadata only).
  - Canonical `is_relative_to()` traversal protection.
  - Explicit symlink refusal (`is_symlink()` + POSIX `O_NOFOLLOW`).
  - Atomic exclusive file creation (`O_CREAT | O_EXCL`) preventing unintended overwrites.
  - Incremental streaming per-file size limit and total storage capacity limit (`OPENAUTOML_MAX_TOTAL_STORAGE_MB`), with automatic partial-file cleanup on failure.
  - Structured handling of `PermissionError` and `ENOSPC` disk-full errors.
  - API-safe `StoredFileMetadata` excluding absolute OS paths, plus safe `cleanup_temporary()`.
- [x] Public dataset metadata schemas (`DatasetMetadataResponse`) omit `storage_key` and filesystem paths.
- [x] Dataset loader rejects unsupported extensions, zero-byte files, oversized files, NUL-byte disguised binaries, excessive rows/columns, XLSX zip-slip entries, excessive ZIP members, excessive uncompressed size, and zip-bomb compression ratios.
- [x] Strict RFC 8259 JSON serialization handling `NaN`, `NaT`, `pd.NA`, `±Infinity`, dates, `Decimal`, bytes, and arbitrary objects.
- [x] CI workflow with minimal permissions (`contents: read`), Ruff security rules (`S`), `pip-audit`, and `npm audit`.

## Required in Parallel Milestone 2 Tasks (AML-021 & AML-022)

- [ ] **AML-021 (Upload & Lifecycle):**
  - Stream `UploadFile` through `LocalStorageService.save_stream()` enforcing byte limits incrementally without buffering unbounded payloads in memory.
  - Clean up temporary/stored files whenever validation or DB commit fails (`try/except` rollback cleanup).
  - Set safe download headers on `GET /api/datasets/{dataset_id}/download`: `Content-Disposition: attachment; filename="<sanitized_original_filename>"` and `X-Content-Type-Options: nosniff`.
  - Ensure `DELETE /api/datasets/{dataset_id}` removes both metadata record and backing file cleanly without leaving active dangling records.
- [ ] **AML-022 (Preview & Analysis):**
  - Access files strictly through `DatasetAccessService` (enforcing UUID validation, `status == "ready"`, and safe storage resolution).
  - Enforce bounded preview window (`1 <= rows <= 100`, `offset >= 0`) to prevent huge JSON payloads.
  - Render untrusted cell values as plain text in React (never `dangerouslySetInnerHTML`).

## Required in Milestones 3–5 (ML Training, Export & Prediction)

- [ ] Run training asynchronously with timeouts and bounded concurrency so normal API requests stay responsive.
- [ ] Compute and store SHA-256 checksums for every exported model artifact; verify before loading for inference.
- [ ] Never accept arbitrary user-uploaded `.pkl`/`.joblib` files.
- [ ] Validate prediction input columns/types strictly against stored `feature_schema_json`.
- [ ] Sanitize CSV/Excel report exports against spreadsheet formula injection.

## Required Before Any Public / Multi-User Deployment

- [ ] Authentication and session/token security.
- [ ] Per-user authorization checks on every dataset, experiment, and model ID (prevent IDOR).
- [ ] HTTPS/TLS termination, CSRF protection if cookies are introduced, and API rate limiting.
- [ ] Explicit data retention and deletion policies.
