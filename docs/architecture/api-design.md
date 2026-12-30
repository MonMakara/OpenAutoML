# API Design

All backend HTTP endpoints use FastAPI, JSON payloads, Pydantic v2 validation schemas, and standard HTTP status codes.

---

## Currently Implemented Endpoints

| Method | Path | Response | Status |
| --- | --- | --- | --- |
| `GET` | `/` | Welcome payload with links to `/api/health` and `/docs` | **Implemented** |
| `GET` | `/api/health` | `{"status": "ok", "app": "OpenAutoML", "version": "0.1.0"}` | **Implemented** |

---

## Planned Endpoints (Not Yet Implemented)

| Milestone | Method | Path | Purpose |
| --- | --- | --- | --- |
| M2 (v0.1) | `POST` | `/api/datasets/upload` | Validate and store an uploaded CSV/XLSX dataset |
| M2 (v0.1) | `GET` | `/api/datasets` | List uploaded datasets |
| M2 (v0.1) | `GET` | `/api/datasets/{id}` | Retrieve dataset metadata |
| M2 (v0.1) | `GET` | `/api/datasets/{id}/preview` | Return top N rows (`DatasetPreview`) |
| M2 (v0.1) | `GET` | `/api/datasets/{id}/analysis` | Return summary statistics (`DatasetAnalysis`) |
| M2 (v0.1) | `DELETE` | `/api/datasets/{id}` | Delete dataset metadata and stored file |
| M3–M4 | `POST` | `/api/experiments` | Create experiment config (target, problem type, metric, preprocessing) |
| M4 | `POST` | `/api/experiments/{id}/train` | Start bounded training job |
| M4 | `GET` | `/api/experiments/{id}/status` | Poll training job status, progress, and failure info |
| M4 | `POST` | `/api/experiments/{id}/cancel` | Request cancellation of an active training job |
| M4 | `GET` | `/api/experiments/{id}/results` | Compare evaluated candidate models |
| M5 | `GET` | `/api/models/{id}/download` | Download serialized pipeline artifact |
| M5 | `POST` | `/api/models/{id}/predict` | Run single or batch inference with schema validation |

---

## Conventions & Compatibility Rules

- **Error format:** Errors return JSON `{"detail": "<human-readable message>"}`. Unhandled exceptions return HTTP `500` with `{"detail": "Internal server error."}` (no stack trace leakage).
- **Status codes:**
  - `200 OK` / `201 Created` / `202 Accepted` (async jobs)
  - `400 Bad Request` (malformed input or domain validation error)
  - `404 Not Found` (missing resource ID)
  - `413 Payload Too Large` (exceeding upload size limit)
  - `415 Unsupported Media Type` (disallowed file extension)
  - `422 Unprocessable Entity` (Pydantic schema or dataset structure error)
- **Strict JSON:** Numeric responses must never emit `NaN`, `Infinity`, or `-Infinity`.
- **Backward compatibility:** Shared schemas in `backend/app/schemas/` are contracts. Any breaking field rename or removal requires coordination between developers and a documented update here.
