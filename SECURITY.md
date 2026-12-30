# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in OpenAutoML, **please do not open a public GitHub issue**.

Instead:
1. Report it privately using GitHub Private Security Advisories at <https://github.com/MonMakara/OpenAutoML/security/advisories/new> (or contact the repository maintainers directly via <https://github.com/MonMakara/OpenAutoML>).
2. Provide a clear description, reproduction steps (using synthetic data only), and potential impact.
3. Maintainers aim to acknowledge reports within 5 business days and coordinate a fix before public disclosure.

---

## Deployment Scope & Trust Warning

> **Important:** OpenAutoML is currently designed for **local, single-user development use only**.  
> Authentication, authorization, rate limiting, and multi-tenant isolation are **not yet implemented**. Do **not** expose the current application to the public internet without adding appropriate authentication, TLS, reverse-proxy limits, and tenant isolation.

---

## Security Controls Status

### Currently Implemented (Milestones 1.1–7)
- **Configuration safety:** Environment-driven settings (`backend/app/core/config.py`), `.env.example` placeholders only, `.env` ignored by Git, and production mode rejects `OPENAUTOML_DEBUG=true`.
- **CORS tightening:** Explicit allowed methods/headers and `allow_credentials=False` by default.
- **Error redaction & strict JSON:** Unhandled FastAPI exceptions log server-side and return a generic HTTP 500 JSON message without stack traces; `RequestValidationError` sanitizes non-finite floats (`NaN`/`Inf`) so malformed numerical payloads return RFC 8259-compliant HTTP 422 JSON.
- **Storage containment (`backend/app/core/storage.py`):** `LocalStorageService` uses random UUID4 storage keys, sanitizes display filenames separately from paths, enforces canonical `is_relative_to()` containment, refuses symlinks (`O_NOFOLLOW`), prevents unintended overwrites (`O_EXCL`), streams uploads with per-file and total storage quotas, computes streaming SHA-256 checksums, and cleans up temporary files.
- **Dataset parser hardening (`backend/app/ml_engine/dataset_loader.py`):**
  - Allowed extensions restricted to `.csv` and `.xlsx`.
  - Streaming upload size cap plus row count and column count limits enforced.
  - CSV binary/NUL-byte sniffing prior to pandas parsing.
  - XLSX ZIP validation blocking zip-slip paths, excessive archive entries, excessive uncompressed sizes, and zip-bomb compression ratios.
  - Duplicate/blank header normalization and non-finite (`NaN`/`inf`) JSON sanitization.
- **Export safety:** Formula-injection neutralization on user-facing CSV report exports (Milestone 3 EDA exports).
- **ML engine & training isolation (Milestones 4–7):**
  - Pure `ml_engine/` modules are statically AST-audited for zero `eval`/`exec`/`compile`/`__import__`/`pickle`/`joblib`/`subprocess`/web/DB imports.
  - Allowlist-only model instantiation (`backend/app/ml_engine/training/factory.py`), strict parameter bounds, cross-task validation, and domain-checked target transformations.
  - Resource-bounded isolated local subprocess workers (`TrainingJobManager`) with thread caps (`OMP_NUM_THREADS=1`), bounded concurrency, cooperative + signal-escalated cancellation, and startup interrupted-run recovery.
  - Trusted internal pipeline artifacts (`TrainingArtifactStore`) stored under `storage/models/` and verified via SHA-256 **before** any `joblib.load()`; internal `storage_key` and filesystem paths are never exposed in API responses, and arbitrary user-uploaded `.pkl`/`.joblib` files are never accepted.
- **Frontend safety:** Centralized API clients with `AbortController` timeouts/cancellation, plain-text rendering of uploaded cell values, and zero `dangerouslySetInnerHTML`.

### Not Yet Implemented (Planned for Future Milestones)
- External model export/download integrity policies and hardened online prediction input limits (Milestone 8+).
- Authentication, authorization, RBAC, rate limiting, and per-user data isolation for multi-user deployments (Post-v1.0).

For the full threat analysis, see [docs/security/threat-model.md](docs/security/threat-model.md) and [docs/security/security-requirements.md](docs/security/security-requirements.md).
