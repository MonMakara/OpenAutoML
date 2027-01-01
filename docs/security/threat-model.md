# Threat Model

This threat model identifies the primary security risks for OpenAutoML across its verified local implementation (Milestones 1–11) and future planned milestones.

---

## 1. System Trust Boundaries

1. **Untrusted Input Boundary:** User-uploaded CSV/XLSX files, filenames, HTTP query/body inputs (including preprocessing configs, experiment configs, training parameters, and future prediction payloads).
2. **Storage Boundary:** Local filesystem under `storage/` (`datasets`, `models`, `reports`, `temporary`).
3. **ML Execution Boundary:** Parsing untrusted files with `pandas`/`openpyxl`, executing preprocessing and CPU/memory-intensive scikit-learn training jobs inside isolated worker subprocesses, and serializing/deserializing internal model artifacts.
4. **Deployment Boundary:**
   - **Current:** Local single-user machine (`127.0.0.1`).
   - **Future:** Shared / multi-user deployment (requires authentication, authorization, TLS, rate limiting, tenant isolation).

---

## 2. Prioritized Threats & Mitigations

| ID | Threat | Risk | Status & Mitigation |
| --- | --- | --- | --- |
| T-01 | **Path Traversal via Uploaded Filename** (`../../etc/...`) | High | **Implemented (M1.1–M2):** `LocalStorageService` ignores user filenames on disk, uses UUID4 keys, enforces canonical `is_relative_to()` containment, refuses symlinks (`O_NOFOLLOW`), and blocks overwrites (`O_EXCL`). |
| T-02 | **XLSX Zip Bomb / Zip Slip** (tiny `.xlsx` expands to GBs or contains `../` archive paths) | High | **Implemented (M1.1):** `_validate_xlsx_archive()` validates ZIP magic, blocks traversal entries, caps member count, uncompressed bytes, and compression ratio before `openpyxl` opens the file. |
| T-03 | **Parser & Upload Resource Exhaustion** (huge uploads, huge CSVs, or disguised binaries) | High | **Implemented (M1.1–M2):** Streaming upload size cap (`LocalStorageService.save_stream`) with total storage quotas and temp cleanup; `load_dataset()` rejects binary NUL bytes, reads at most `max_rows + 1`, and enforces max columns. |
| T-04 | **Unsafe Model Deserialization** (arbitrary code execution via malicious `.joblib`/`.pkl`) | Critical | **Implemented (M6–M10):** No user model upload/import endpoint exists; `TrainingArtifactStore` only loads application-managed artifacts from `storage/models/` after verifying DB ownership and SHA-256 digest before `joblib.load()` (verified in training, optimization, evaluation, and explainability workers). |
| T-05 | **Sensitive Information Leakage in Errors/Logs** | Medium | **Implemented (M1.1–M10):** Global HTTP 500 handler returns generic message; `RequestValidationError` sanitizes non-finite floats (`NaN`/`Inf`); `OPENAUTOML_DEBUG=true` forbidden in `production`; `storage_key`, `diagnostics_storage_key`, `results_storage_key`, and OS paths redacted from API responses and worker errors; sensitive feature columns redacted in error diagnostics. |
| T-06 | **Overly Permissive CORS** | Medium | **Implemented (M1.1):** Explicit allowed origins, methods, and headers; `allow_credentials=False` by default. |
| T-07 | **Spreadsheet Formula Injection (`=CMD|...`) & HTML XSS in Reports** | Medium | **Implemented (M3 EDA, M8 Optimization, M9 Evaluation, M10 XAI reports):** CSV exports neutralize cells starting with `=`, `+`, `-`, `@`, tab, or CR; HTML evaluation and XAI reports escape all untrusted strings and serve strict `Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'`, `X-Content-Type-Options: nosniff`, and `Cache-Control: no-store`; original uploaded files are preserved verbatim on raw download with documented spreadsheet risk. |
| T-08 | **XSS via Untrusted Dataset Values in UI** | Medium | **Implemented (M1.1–M10):** React escapes text by default; `frontend/AGENTS.md` forbids `dangerouslySetInnerHTML`; custom SVG charts render plain text labels. |
| T-09 | **DoS via Expensive ML Training/Optimization/Evaluation/XAI Jobs or Arbitrary Code Injection** | High | **Implemented (M6–M11):** Allowlist-only estimator factory (`factory.py`), search space registry (`search_spaces.py`), and fixed `ALLOWED_WORKER_MODULES` subprocess allowlist (`shell=False`); pre-flight grid explosion guard (`max_grid_combinations <= 500`), hard trial/duration/worker/queue/report/curve/scatter/SHAP/LIME/PDP/ICE caps, static AST audits forbidding `eval`/`exec`/`shell=True`/`shutil.rmtree`, POSIX process-group isolated workers with BLAS thread caps, single-scheduler lease, fencing tokens, PID start-tick guards, safe cancellation, and timeout enforcement. |
| T-10 | **Broken Access Control / IDOR in Multi-User Deployment** | Critical (multi-user) | **Not Yet Implemented (Post-v1.0):** Clearly documented as trusted local single-user only; authentication, authorization, and per-user ownership checks are required before public hosting. |
| T-11 | **Vulnerable Dependencies** | Medium | **Implemented (CI):** `pip-audit` and `npm audit --audit-level=high` configured in `.github/workflows/ci.yml`. |
| T-12 | **Malicious Experiment/Manifest Import & Artifact Tampering (M12)** | High | **Implemented (M12):** Untrusted JSON import enforces 512 KiB limit, rejects `.pkl`/`.joblib`/NUL/`NaN`/`__reduce__`/`storage_key`, requires explicit review confirmation; Model Registry blocks external binary uploads, verifies artifact SHA-256 on registration & integrity checks, and reference-locks active registered artifacts against premature deletion. |
| T-13 | **Tampered Inference Artifacts, Malicious Prediction Inputs, Spreadsheet Formulas & Data Leakage in Exports (M13)** | High | **Implemented (M13):** `RegisteredModelResolver` verifies SHA-256 before every `joblib.load()` and invalidates tampered cache entries; archived versions return `409`; arbitrary `.pkl`/`.joblib` uploads remain blocked; single/batch inputs reject invalid types/NaN/Inf/NUL/oversized strings; `retain_raw_inputs=False` strips raw inputs from persisted DB records & warnings; CSV and XLSX prediction downloads neutralize formula injection (`=`, `+`, `-`, `@`) with `nosniff`/`no-store`/`attachment`; portable ZIP exports exclude raw training rows, secrets, and OS paths and include `checksums.json` + explicit joblib trust-boundary warnings. |
