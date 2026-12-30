# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in OpenAutoML, **please do not open a public GitHub issue**.

Instead:
1. Use GitHub Private Security Advisories (`Security -> Advisories -> Report a vulnerability`) once hosted on GitHub, or contact the repository maintainers directly.
2. Provide a clear description, reproduction steps (using synthetic data only), and potential impact.
3. Maintainers aim to acknowledge reports within 5 business days and coordinate a fix before public disclosure.

---

## Deployment Scope & Trust Warning

> **Important:** OpenAutoML is currently designed for **local, single-user development use only**.  
> Authentication, authorization, rate limiting, and multi-tenant isolation are **not yet implemented**. Do **not** expose the current application to the public internet without adding appropriate authentication, TLS, reverse-proxy limits, and tenant isolation.

---

## Security Controls Status

### Currently Implemented (Milestone 1.1)
- **Configuration safety:** Environment-driven settings (`backend/app/core/config.py`), `.env.example` placeholders only, `.env` ignored by Git, and production mode rejects `OPENAUTOML_DEBUG=true`.
- **CORS tightening:** Explicit allowed methods/headers and `allow_credentials=False` by default.
- **Error redaction:** Unhandled FastAPI exceptions log server-side and return a generic HTTP 500 JSON message without stack traces.
- **Storage containment:** `LocalStorageService` (`backend/app/core/storage.py`) uses random UUID storage keys, sanitizes display filenames separately from paths, and enforces canonical containment checks against directory traversal.
- **Dataset parser hardening (`backend/app/ml_engine/dataset_loader.py`):**
  - Allowed extensions restricted to `.csv` and `.xlsx`.
  - File size, row count, and column count limits enforced.
  - CSV binary/NUL-byte sniffing prior to pandas parsing.
  - XLSX ZIP validation blocking zip-slip paths, excessive archive entries, excessive uncompressed sizes, and zip-bomb compression ratios.
  - Duplicate/blank header normalization and non-finite (`NaN`/`inf`) JSON sanitization.
- **Frontend safety:** Centralized API client with timeouts (`AbortController`), no `dangerouslySetInnerHTML`.

### Planned for Upcoming Milestones (Not Yet Implemented)
- Multipart upload streaming size enforcement & temporary file cleanup (Milestone 2).
- CSV/XLSX formula-injection sanitization on report/prediction export (Milestones 4–5).
- Resource-bounded background ML training workers & job cancellation (Milestones 3–4).
- Trusted model artifact integrity checks (never loading arbitrary user-supplied pickle/joblib files) (Milestone 4).
- Authentication, authorization, RBAC, and per-user data isolation for multi-user deployments (Post-v1.0).

For the full threat analysis, see [docs/security/threat-model.md](docs/security/threat-model.md) and [docs/security/security-requirements.md](docs/security/security-requirements.md).
