# Initial Threat Model

This threat model identifies the primary security risks for OpenAutoML across its current local foundation and planned AutoML milestones.

---

## 1. System Trust Boundaries

1. **Untrusted Input Boundary:** User-uploaded CSV/XLSX files, filenames, HTTP query/body inputs, and future prediction payloads.
2. **Storage Boundary:** Local filesystem under `storage/` (`datasets`, `models`, `reports`, `temporary`).
3. **ML Execution Boundary:** Parsing untrusted files with `pandas`/`openpyxl`, training CPU/memory-intensive scikit-learn models, and serializing/deserializing model artifacts.
4. **Deployment Boundary:**
   - **Current:** Local single-user machine (`127.0.0.1`).
   - **Future:** Shared / multi-user deployment (requires authentication, authorization, TLS, rate limiting, tenant isolation).

---

## 2. Prioritized Threats & Mitigations

| ID | Threat | Risk | Status & Mitigation |
| --- | --- | --- | --- |
| T-01 | **Path Traversal via Uploaded Filename** (`../../etc/...`) | High | **Implemented (foundation):** `LocalStorageService` ignores user filenames on disk, uses UUID4 keys, and enforces canonical `is_relative_to()` containment. |
| T-02 | **XLSX Zip Bomb / Zip Slip** (tiny `.xlsx` expands to GBs or contains `../` archive paths) | High | **Implemented:** `_validate_xlsx_archive()` validates ZIP magic, blocks traversal entries, caps member count, uncompressed bytes, and compression ratio before `openpyxl` opens the file. |
| T-03 | **Parser Resource Exhaustion** (huge row/column CSVs or disguised binaries) | High | **Implemented (file-level):** `load_dataset()` rejects binary NUL bytes, caps file size, reads at most `max_rows + 1`, and enforces max columns. **Planned (M2):** streaming upload size cap before writing to disk. |
| T-04 | **Unsafe Model Deserialization** (arbitrary code execution via malicious `.joblib`/`.pkl`) | Critical | **Policy established; Planned (M4–M5):** Never accept user-uploaded pickle/joblib files; only load server-generated artifacts from `storage/models/` verified against DB metadata and SHA-256 hash. |
| T-05 | **Sensitive Information Leakage in Errors/Logs** | Medium | **Implemented:** Global HTTP 500 handler returns generic message; `OPENAUTOML_DEBUG=true` forbidden in `production`; logging avoids raw row data. |
| T-06 | **Overly Permissive CORS** | Medium | **Implemented:** Explicit allowed origins, methods, and headers; `allow_credentials=False` by default. |
| T-07 | **Spreadsheet Formula Injection (`=CMD|...`)** on CSV/Excel exports | Medium | **Planned (M4–M5):** Neutralize cells starting with `=`, `+`, `-`, `@`, tab, or CR when exporting user-facing CSV/XLSX reports. |
| T-08 | **XSS via Untrusted Dataset Values in UI** | Medium | **Implemented (policy):** React escapes text by default; `frontend/AGENTS.md` forbids `dangerouslySetInnerHTML`. |
| T-09 | **DoS via Expensive ML Training Jobs** | High | **Planned (M3–M4):** Enforce row/column caps, per-job wall-clock timeouts, bounded concurrency, and cancellation support. |
| T-10 | **Broken Access Control / IDOR in Multi-User Deployment** | Critical (multi-user) | **Planned (Post-v1.0):** Clearly document local-only scope today; require auth + per-user ownership checks before public hosting. |
| T-11 | **Vulnerable Dependencies** | Medium | **Implemented (CI):** `pip-audit` and `npm audit --audit-level=high` configured in `.github/workflows/ci.yml`. |
