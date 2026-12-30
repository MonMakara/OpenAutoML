# Security Requirements

This checklist tracks concrete security requirements across OpenAutoML milestones.

## Implemented (Milestone 1.1)

- [x] Environment-driven configuration with safe defaults (`backend/app/core/config.py`, `.env.example`).
- [x] Production mode blocks `OPENAUTOML_DEBUG=true`.
- [x] Restrictive CORS defaults (`allow_credentials=False`, explicit methods and headers).
- [x] Generic HTTP 500 JSON responses without stack trace leakage.
- [x] UUID-based local storage keys, filename sanitization, and canonical path containment (`backend/app/core/storage.py`).
- [x] Dataset loader rejects unsupported extensions, zero-byte files, oversized files, NUL-byte disguised binaries, excessive rows/columns, XLSX zip-slip entries, excessive ZIP members, excessive uncompressed size, and zip-bomb compression ratios.
- [x] Strict JSON serialization preventing `NaN`/`Infinity` crashes or malformed JSON.
- [x] CI workflow with minimal permissions (`contents: read`), Ruff security rules (`S`), `pip-audit`, and `npm audit`.

## Required in Milestone 2 (Dataset Upload API & Storage)

- [ ] Enforce upload size limit incrementally while streaming multipart uploads (do not buffer unbounded uploads in memory).
- [ ] Clean up temporary files reliably on validation failure (`try/finally`).
- [ ] Store sanitized display filename in SQLite and random UUID storage key on disk via `LocalStorageService`.
- [ ] Verify dataset deletion removes both database metadata and physical file.
- [ ] Enforce total local storage capacity warning/limit where appropriate.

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
