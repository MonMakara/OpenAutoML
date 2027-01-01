# API Design & Shared Contracts

All backend HTTP endpoints use FastAPI, JSON payloads, Pydantic v2 validation schemas (`backend/app/schemas/`), and standard HTTP status codes.

---

## 1. API Versioning Convention

- Pre-v1.0 endpoints use the `/api/` prefix (consistent with existing `/api/health`).
- Changes to published response contracts must remain **additive and backward-compatible**.
- If breaking changes become necessary at or after v1.0, a versioned prefix (`/api/v1/`) will be introduced cleanly alongside documented deprecation timelines.

---

## 2. Currently Implemented Endpoints

| Method | Path | Response | Status |
| --- | --- | --- | --- |
| `GET` | `/` | Welcome payload with links to `/api/health` and `/docs` | **Implemented** |
| `GET` | `/api/health` | `{"status": "ok", "app": "OpenAutoML", "version": "0.1.0"}` | **Implemented** |
| `POST` | `/api/datasets/upload` | `201 Created` — `DatasetUploadResponse` | **Implemented (AML-021)** |
| `GET` | `/api/datasets` | `200 OK` — `DatasetListResponse` | **Implemented (AML-021)** |
| `GET` | `/api/datasets/{dataset_id}` | `200 OK` — `DatasetMetadataResponse` | **Implemented (AML-021)** |
| `PATCH` | `/api/datasets/{dataset_id}` | `200 OK` — `DatasetMetadataResponse` | **Implemented (AML-021)** |
| `DELETE` | `/api/datasets/{dataset_id}` | `200 OK` — `DatasetDeleteResponse` | **Implemented (AML-021)** |
| `GET` | `/api/datasets/{dataset_id}/download` | `200 OK` — streaming original file with attachment headers | **Implemented (AML-021)** |
| `GET` | `/api/datasets/{dataset_id}/preview` | `200 OK` — `DatasetPreviewResponse` | **Implemented (AML-022)** |
| `GET` | `/api/datasets/{dataset_id}/analysis` | `200 OK` — `DatasetAnalysisResponse` | **Implemented (AML-022)** |
| `GET` | `/api/datasets/{dataset_id}/eda/overview` | `200 OK` — `EdaOverviewResponse` | **Implemented (AML-030)** |
| `POST` | `/api/datasets/{dataset_id}/eda/univariate` | `200 OK` — `EdaEnvelopeResponse` | **Implemented (AML-030)** |
| `POST` | `/api/datasets/{dataset_id}/eda/bivariate` | `200 OK` — `EdaEnvelopeResponse` | **Implemented (AML-030)** |
| `POST` | `/api/datasets/{dataset_id}/eda/correlation` | `200 OK` — `EdaEnvelopeResponse` | **Implemented (AML-030)** |
| `POST` | `/api/datasets/{dataset_id}/eda/missing-values` | `200 OK` — `EdaEnvelopeResponse` | **Implemented (AML-030)** |
| `POST` | `/api/datasets/{dataset_id}/eda/outliers` | `200 OK` — `EdaEnvelopeResponse` | **Implemented (AML-030)** |
| `POST` | `/api/datasets/{dataset_id}/eda/target` | `200 OK` — `EdaEnvelopeResponse` | **Implemented (AML-030)** |
| `POST` | `/api/datasets/{dataset_id}/eda/insights` | `200 OK` — `EdaEnvelopeResponse` | **Implemented (AML-030)** |
| `POST` | `/api/datasets/{dataset_id}/eda/export` | `200 OK` — JSON or CSV attachment (`X-Content-Type-Options: nosniff`) | **Implemented (AML-030)** |
| `GET` | `/api/datasets/{dataset_id}/preprocessing/options` | `200 OK` — `PreprocessingOptionsResponse` | **Implemented (AML-040)** |
| `POST` | `/api/datasets/{dataset_id}/preprocessing/recommendations` | `200 OK` — rule-based recommendations & starter config | **Implemented (AML-040)** |
| `POST` | `/api/datasets/{dataset_id}/preprocessing/validate` | `200 OK` — config compatibility & step diagnostics | **Implemented (AML-040)** |
| `POST` | `/api/datasets/{dataset_id}/preprocessing/preview` | `200 OK` — isolated exploratory before-and-after preview | **Implemented (AML-040)** |
| `POST` | `/api/datasets/{dataset_id}/preprocessing/configurations` | `201 Created` — `PreprocessingConfigRecordResponse` | **Implemented (AML-040)** |
| `GET` | `/api/datasets/{dataset_id}/preprocessing/configurations` | `200 OK` — `PreprocessingConfigListResponse` | **Implemented (AML-040)** |
| `GET` | `/api/preprocessing/configurations/{configuration_id}` | `200 OK` — `PreprocessingConfigRecordResponse` | **Implemented (AML-040)** |
| `PATCH` | `/api/preprocessing/configurations/{configuration_id}` | `200 OK` — `PreprocessingConfigRecordResponse` (version++) | **Implemented (AML-040)** |
| `POST` | `/api/preprocessing/configurations/{configuration_id}/duplicate` | `201 Created` — `PreprocessingConfigRecordResponse` | **Implemented (AML-040)** |
| `DELETE` | `/api/preprocessing/configurations/{configuration_id}` | `200 OK` — `PreprocessingConfigDeleteResponse` | **Implemented (AML-040)** |
| `GET` | `/api/preprocessing/configurations/{configuration_id}/export` | `200 OK` — strict JSON attachment | **Implemented (AML-040)** |
| `POST` | `/api/datasets/{dataset_id}/preprocessing/configurations/import` | `200 OK` — validated imported config for review | **Implemented (AML-040)** |
| `GET` | `/api/ml/problem-types` | `200 OK` — supported & unsupported ML problem types | **Implemented (AML-050)** |
| `GET` | `/api/ml/metrics` | `200 OK` — task-aware evaluation metrics registry | **Implemented (AML-050)** |
| `GET` | `/api/ml/splitting-strategies` | `200 OK` — dataset splitting strategies & defaults | **Implemented (AML-050)** |
| `GET` | `/api/ml/cross-validation-strategies` | `200 OK` — 7 CV strategies & governance rules | **Implemented (AML-050)** |
| `GET` | `/api/ml/imbalance-strategies` | `200 OK` — 5 imbalance strategies & fold rules | **Implemented (AML-050)** |
| `GET` | `/api/ml/resource-profiles` | `200 OK` — local training resource profiles & disclaimer | **Implemented (AML-050)** |
| `POST` | `/api/datasets/{dataset_id}/ml/problem-recommendation` | `200 OK` — target analysis & confirmable recommendation | **Implemented (AML-050)** |
| `POST` | `/api/experiments` | `201 Created` — `ExperimentRecordResponse` | **Implemented (AML-050)** |
| `GET` | `/api/experiments` | `200 OK` — `ExperimentListResponse` (paginated) | **Implemented (AML-050)** |
| `GET` | `/api/experiments/{experiment_id}` | `200 OK` — `ExperimentRecordResponse` | **Implemented (AML-050)** |
| `PATCH` | `/api/experiments/{experiment_id}` | `200 OK` — `ExperimentRecordResponse` (version++) | **Implemented (AML-050)** |
| `POST` | `/api/experiments/{experiment_id}/duplicate` | `201 Created` — `ExperimentRecordResponse` (fresh v1 draft) | **Implemented (AML-050)** |
| `DELETE` | `/api/experiments/{experiment_id}` | `200 OK` — `ExperimentDeleteResponse` (cleans manifests) | **Implemented (AML-050)** |
| `POST` | `/api/experiments/{experiment_id}/validate` | `200 OK` — comprehensive training-readiness validation report | **Implemented (AML-050)** |
| `POST` | `/api/experiments/{experiment_id}/split` | `201 Created` — `DatasetSplitResponse` (manifest persisted) | **Implemented (AML-050)** |
| `GET` | `/api/experiments/{experiment_id}/split` | `200 OK` — `DatasetSplitResponse` (checksum-verified) | **Implemented (AML-050)** |
| `POST` | `/api/experiments/{experiment_id}/snapshot` | `201 Created` — `ExperimentSnapshotResponse` (immutable) | **Implemented (AML-050)** |
| `GET` | `/api/experiments/{experiment_id}/snapshots` | `200 OK` — `list[ExperimentSnapshotResponse]` | **Implemented (AML-050)** |
| `GET` | `/api/ml/classification/models` | `200 OK` — authoritative classification algorithm registry & profiles | **Implemented (AML-060)** |
| `POST` | `/api/training/runs` | `201 Created` — `TrainingRunDetailResponse` (non-blocking) | **Implemented (AML-060)** |
| `GET` | `/api/training/runs` | `200 OK` — `TrainingRunListResponse` (paginated history) | **Implemented (AML-060)** |
| `GET` | `/api/training/runs/{run_id}` | `200 OK` — `TrainingRunDetailResponse` | **Implemented (AML-060)** |
| `GET` | `/api/training/runs/{run_id}/status` | `200 OK` — `TrainingRunStatusResponse` (genuine stage/fold/elapsed) | **Implemented (AML-060)** |
| `GET` | `/api/training/runs/{run_id}/results` | `200 OK` — `TrainingRunResultsResponse` (ranked validation metrics) | **Implemented (AML-060)** |
| `POST` | `/api/training/runs/{run_id}/cancel` | `200 OK` — `TrainingCancelResponse` (`cancelling` / `cancelled`) | **Implemented (AML-060)** |
| `GET` | `/api/training/runs/{run_id}/candidates` | `200 OK` — `list[TrainingCandidateSummaryResponse]` | **Implemented (AML-060)** |
| `GET` | `/api/training/runs/{run_id}/candidates/{candidate_id}` | `200 OK` — `TrainingCandidateDetailResponse` | **Implemented (AML-060)** |
| `POST` | `/api/training/runs/{run_id}/refit` | `201 Created` — `TrainingArtifactResponse` (internal SHA-256 bundle) | **Implemented (AML-060)** |
| `GET` | `/api/jobs` | `200 OK` — `JobListResponse` (paginated, filterable + status counts) | **Implemented (AML-110)** |
| `GET` | `/api/jobs/{job_id}` | `200 OK` — `JobDetailResponse` (attempts, deps, eligibility, route) | **Implemented (AML-110)** |
| `GET` | `/api/jobs/{job_id}/status` | `200 OK` — `JobStatusResponse` (stage, progress, worker liveness) | **Implemented (AML-110)** |
| `GET` | `/api/jobs/{job_id}/events` | `200 OK` — `JobEventsResponse` (paginated redacted events) | **Implemented (AML-110)** |
| `GET` | `/api/jobs/{job_id}/logs` | `200 OK` — `JobLogsResponse` (bounded redacted attempt logs) | **Implemented (AML-110)** |
| `GET` | `/api/jobs/{job_id}/attempts` | `200 OK` — `JobAttemptsResponse` | **Implemented (AML-110)** |
| `POST` | `/api/jobs/{job_id}/cancel` | `200 OK` — `JobActionResponse` (safe process-group stop) | **Implemented (AML-110)** |
| `POST` | `/api/jobs/{job_id}/retry` | `200 OK` — `JobActionResponse` (workload-aware retry) | **Implemented (AML-110)** |
| `POST` | `/api/jobs/{job_id}/resume` | `200 OK` — `JobActionResponse` (capability-honest resume) | **Implemented (AML-110)** |
| `GET` | `/api/system/resources` | `200 OK` — genuine scoped host/app/worker telemetry & limits | **Implemented (AML-110)** |
| `GET` | `/api/system/workers` | `200 OK` — active isolated workers & scheduler status | **Implemented (AML-110)** |
| `GET` | `/api/system/queue` | `200 OK` — durable queue counts & waiting/running jobs | **Implemented (AML-110)** |
| `GET` | `/api/system/settings` | `200 OK` — validated local execution settings & lockouts | **Implemented (AML-110)** |
| `PATCH` | `/api/system/settings` | `200 OK` — live-apply validated local execution settings | **Implemented (AML-110)** |
| `POST` | `/api/system/maintenance/cleanup` | `200 OK` — reference-aware expired log/temp/event cleanup | **Implemented (AML-110)** |

---

## 3. Milestone 2 Dataset API Contracts (Implemented & Verified)

### 3.1 Dataset Management Endpoints (`backend/app/api/dataset_management.py`)

| Method | Path | Request | Success Response | Error Statuses |
| --- | --- | --- | --- | --- |
| `POST` | `/api/datasets/upload` | `multipart/form-data`: `file` (`.csv` or `.xlsx`), optional `display_name` | `201 Created` — `DatasetUploadResponse` | `400`, `413`, `415`, `422`, `500` |
| `GET` | `/api/datasets` | Query: `limit` (`1..100`, default `20`), `offset` (`>= 0`, default `0`), optional `status` | `200 OK` — `DatasetListResponse` (`items`, `pagination`) | `422`, `500` |
| `GET` | `/api/datasets/{dataset_id}` | Path: UUID `dataset_id` | `200 OK` — `DatasetMetadataResponse` | `404`, `422`, `500` |
| `PATCH` | `/api/datasets/{dataset_id}` | Path: UUID `dataset_id`; Body: `DatasetUpdateRequest` (`display_name`) | `200 OK` — `DatasetMetadataResponse` | `404`, `422`, `500` |
| `DELETE` | `/api/datasets/{dataset_id}` | Path: UUID `dataset_id` | `200 OK` — `DatasetDeleteResponse` | `404`, `409`, `422`, `500` |
| `GET` | `/api/datasets/{dataset_id}/download` | Path: UUID `dataset_id` | `200 OK` — streaming file (`text/csv` or `.xlsx` MIME) with `Content-Disposition: attachment; filename="<sanitized_original_filename>"` and `X-Content-Type-Options: nosniff` | `404`, `409`, `422`, `500` |

### 3.2 Dataset Inspection Endpoints (`backend/app/api/dataset_inspection.py`)

| Method | Path | Request | Success Response | Error Statuses |
| --- | --- | --- | --- | --- |
| `GET` | `/api/datasets/{dataset_id}/preview` | Path: UUID `dataset_id`; Query: `page` (`>= 1`), `page_size` (`1..100`, default `10`) or legacy `rows` (`1..100`) & `offset` (`>= 0`) | `200 OK` — `DatasetPreviewResponse` | `404`, `409`, `422`, `500` |
| `GET` | `/api/datasets/{dataset_id}/analysis` | Path: UUID `dataset_id` | `200 OK` — `DatasetAnalysisResponse` | `404`, `409`, `422`, `500` |

---

## 4. Contract Details & Invariants

### 4.1 Dataset Status Values (`DatasetStatus`)
- `uploading`: Record created while upload/validation is in progress.
- `ready`: File validated, stored safely, row/column counts recorded; eligible for preview, analysis, and download.
- `failed`: Validation or processing failed; not eligible for preview/analysis/download (`409 Conflict`).
- `deleting`: Deletion in progress; not eligible for preview/analysis/download (`409 Conflict`).

### 4.2 Public Metadata Safety
`DatasetMetadataResponse` exposes: `id`, `display_name`, `original_filename`, `file_format`, `file_size_bytes`, `sha256_checksum`, `row_count`, `column_count`, `status`, `created_at`, `updated_at`.  
It **never** exposes `storage_key` or absolute OS paths.

### 4.3 Pagination Structure (`PaginationMeta`)
```json
{
  "items": [],
  "pagination": {
    "total": 42,
    "limit": 20,
    "offset": 0,
    "has_more": true
  }
}
```
Ordering is deterministic: `created_at DESC, id DESC`.

### 4.4 Consistent Error Envelope (`ErrorResponse`)
```json
{
  "detail": "Dataset not found.",
  "code": "DATASET_NOT_FOUND"
}
```
Standard machine-readable error codes (`backend/app/services/exceptions.py`):
- `422` `INVALID_DATASET_ID` — `dataset_id` is not a valid UUID.
- `404` `DATASET_NOT_FOUND` — Valid UUID, but no matching dataset record exists.
- `409` `DATASET_NOT_READY` — Dataset exists but `status != "ready"`.
- `415` `UNSUPPORTED_DATASET_FORMAT` — File extension/format is not `.csv` or `.xlsx`.
- `413` `DATASET_TOO_LARGE` — File exceeds `max_upload_size_bytes` or storage quota.
- `422` `DATASET_VALIDATION_ERROR` — Empty, malformed, unsafe XLSX archive, or exceeds row/column limits.
- `500` `DATASET_STORAGE_MISSING` — Ready DB record is missing its backing file (OS path redacted).
- `500` (unhandled) — `{"detail": "Internal server error."}` (stack trace logged server-side only).

### 4.5 Preview & Analysis Strict JSON Serialization Rules
All responses must be strict RFC 8259 JSON (`allow_nan=False`):
- Missing values (`NaN`, `NaT`, `pd.NA`, `None`) -> `null`
- Non-finite numerical values (`+Infinity`, `-Infinity`) -> `null` (and excluded from numerical `min`/`max`/`mean`/`median`)
- Temporal values (`datetime`, `date`, `time`, `pd.Timestamp`) -> ISO-8601 strings
- `Decimal` -> `float` if finite, else `null`
- `bytes` -> UTF-8 string with replacement characters (`errors="replace"`)
- Any other unsupported object -> `str(value)` fallback

---

## 5. Planned Future Endpoints (Post-v1.0, Not Yet Implemented)

- Multi-user authentication, authorization, and workspace/tenant endpoints (post-v1.0).

---

## Supervised Training API (Milestones 6–7 — `AML-060` & `AML-070`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/ml/classification/models` | Authoritative registry of 11 core + 3 optional classifiers, profiles, and baseline strategies |
| `GET` | `/api/ml/regression/models` | Authoritative registry of 14 core + 3 optional regressors, profiles, baseline strategies, and optional target transforms |
| `POST` | `/api/training/runs` | Validate and submit a non-blocking classification or regression training run (`201`) |
| `GET` | `/api/training/runs` | List training runs with bounded pagination (`limit`, `offset`) and optional filters (`experiment_id`, `dataset_id`, `problem_type`, `status`) |
| `GET` | `/api/training/runs/{run_id}` | Retrieve full training run metadata, config, candidates, and artifacts |
| `GET` | `/api/training/runs/{run_id}/status` | Poll genuine live execution stage, active candidate/fold, and elapsed time |
| `GET` | `/api/training/runs/{run_id}/results` | Retrieve ranked validation/CV candidate results, regression residual diagnostics (`diagnostics`), target metadata, and artifacts |
| `POST` | `/api/training/runs/{run_id}/cancel` | Safely request cooperative/signal-escalated cancellation |
| `GET` | `/api/training/runs/{run_id}/candidates` | List candidate executions for a run |
| `GET` | `/api/training/runs/{run_id}/candidates/{candidate_id}` | Retrieve per-fold metrics, effective hyperparameters, adjustments, and diagnostics |
| `POST` | `/api/training/runs/{run_id}/refit` | Refit selected candidate on permitted development partitions only and save SHA-256-verified internal artifact (`201`) |

---

## Hyperparameter Optimization API (Milestone 8 — `AML-080`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/ml/optimization/methods` | Authoritative search methods (`grid_search`, `random_search`, optional `optuna_tpe`), Optuna availability, task profiles & hard system limits |
| `GET` | `/api/ml/models/{model_id}/search-space` | Authoritative validated hyperparameter search space, distributions, conditional rules & default grid combination count |
| `POST` | `/api/optimization/runs` | Validate and submit a non-blocking classification or regression optimization run (`201`) |
| `GET` | `/api/optimization/runs` | List optimization runs with bounded pagination and filters (`experiment_id`, `dataset_id`, `problem_type`, `status`, `method`) |
| `GET` | `/api/optimization/runs/{run_id}` | Retrieve full optimization run metadata, config, work estimate, ranking summary & artifacts |
| `GET` | `/api/optimization/runs/{run_id}/status` | Poll genuine live execution progress (stage, model, trial, fold, completed/failed/pruned, remaining budget, best score, elapsed time) |
| `GET` | `/api/optimization/runs/{run_id}/trials` | Paginated list of trials for a run with optional `model_id` and `status` filters |
| `GET` | `/api/optimization/runs/{run_id}/trials/{trial_id}` | Inspect one trial's effective hyperparameters, adjustments, early stopping info, pruning reason & fold metrics |
| `GET` | `/api/optimization/runs/{run_id}/results` | Retrieve direction-aware trial ranking, default vs. optimized vs. baseline deltas, optimization history, duration summary, non-causal importance & artifacts |
| `POST` | `/api/optimization/runs/{run_id}/cancel` | Safely request cooperative/signal-escalated cancellation |
| `POST` | `/api/optimization/runs/{run_id}/resume` | Continue remaining trials of an `interrupted` or `cancelled` run while preserving completed trials |
| `POST` | `/api/optimization/runs/{run_id}/refit` | Refit an eligible trial strictly on permitted development data and save SHA-256-verified internal artifact (`201`) |
| `GET` | `/api/optimization/runs/{run_id}/export` | Download portable JSON summary or formula-injection-neutralized CSV trial report (`?format=json\|csv`) |
| `POST` | `/api/optimization/configs/validate-import` | Validate an imported portable JSON optimization configuration strictly without code execution |

---

## Model Evaluation & Comparison API (Milestone 9 — `AML-090`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/api/evaluations` | Validate, idempotently deduplicate (`200` if reused, `201` if new), and submit a bounded model evaluation (requires `confirmed_final_evaluation=true` for `held_out_test`) |
| `GET` | `/api/evaluations` | List persisted evaluations with bounded pagination and optional filters (`experiment_id`, `dataset_id`, `problem_type`, `evaluation_source`, `status`) |
| `GET` | `/api/evaluations/test-usage` | Inspect prior held-out test evaluations for `(dataset_id, split_id)` before final confirmation |
| `POST` | `/api/evaluations/compare` | Compare compatible candidates across training runs, optimization runs, and persisted evaluations (strictly separates incompatible groups and held-out reports) |
| `GET` | `/api/evaluations/{evaluation_id}` | Retrieve API-safe evaluation details, summary metrics, insights, warnings, and test-reuse summary (omits `diagnostics_storage_key`) |
| `GET` | `/api/evaluations/{evaluation_id}/status` | Poll genuine background execution status |
| `GET` | `/api/evaluations/{evaluation_id}/metrics` | Retrieve detailed classification report or comprehensive 10-metric regression report |
| `GET` | `/api/evaluations/{evaluation_id}/diagnostics` | Retrieve full bounded evaluation diagnostics, uncertainty, baseline, and generalization summaries |
| `GET` | `/api/evaluations/{evaluation_id}/confusion-matrix` | Classification only (`422` on regression): raw and normalized (`true`/`pred`/`all`) confusion matrices |
| `GET` | `/api/evaluations/{evaluation_id}/roc` | Classification only (`422` on regression): binary or multiclass OvR ROC curves and AUC |
| `GET` | `/api/evaluations/{evaluation_id}/precision-recall` | Classification only (`422` on regression): binary or multiclass OvR PR curves, AP, and trapezoidal PR-AUC |
| `GET` | `/api/evaluations/{evaluation_id}/calibration` | Classification only (`422` on regression): reliability curves, Brier score, ECE, and log loss |
| `GET` | `/api/evaluations/{evaluation_id}/threshold-analysis` | Classification only (`422` on regression): binary threshold sweep (`selection_allowed=false` on held-out test) |
| `GET` | `/api/evaluations/{evaluation_id}/errors` | Classification only (`422` on regression): bounded, redacted misclassification diagnostics |
| `GET` | `/api/evaluations/{evaluation_id}/residuals` | Regression only (`422` on classification): full-data residual summaries, bounded scatters, Q-Q, order, target ranges, and largest errors |
| `POST` | `/api/evaluations/{evaluation_id}/cancel` | Safely request cancellation of an active background evaluation |
| `GET` | `/api/evaluations/{evaluation_id}/report` | Download report (`?format=json\|csv\|html\|markdown`) with `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, and strict CSP on HTML |

---

## Explainable AI (XAI) API (Milestone 10 — `AML-100`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/explainability/methods` | Authoritative 7-method capability registry with runtime availability for optional `shap`/`lime` |
| `POST` | `/api/explainability/runs` | Compute and persist a bounded global explanation run synchronously or in background (`background=true`) (`201`) |
| `GET` | `/api/explainability/runs` | List persisted explainability runs with bounded pagination and filters (`dataset_id`, `experiment_id`, `artifact_id`, `evaluation_id`, `status`) |
| `GET` | `/api/explainability/runs/{run_id}` | Retrieve API-safe run summary, `feature_lineage`, insights, warnings, and linked M9 `evaluation_context` |
| `GET` | `/api/explainability/runs/{run_id}/status` | Poll live background execution status |
| `POST` | `/api/explainability/runs/{run_id}/cancel` | Safely request cancellation of an active background explainability run |
| `GET` | `/api/explainability/runs/{run_id}/importance` | Retrieve model-native importance, linear coefficients, and/or permutation importance |
| `GET` | `/api/explainability/runs/{run_id}/shap` | Retrieve global SHAP summary, beeswarm, and dependence results |
| `GET` | `/api/explainability/runs/{run_id}/partial-dependence` | Retrieve 1D or 2D partial dependence results |
| `GET` | `/api/explainability/runs/{run_id}/ice` | Retrieve Individual Conditional Expectation (ICE / c-ICE) curves and PDP overlay |
| `POST` | `/api/explainability/local` | Generate a local prediction explanation for a permitted development row index or validated manual feature values |
| `GET` | `/api/explainability/runs/{run_id}/export` | Download standalone XAI report (`?format=json\|csv\|html\|markdown`) with CSP/nosniff/no-store headers |
| `GET` | `/api/explainability/runs/{run_id}/combined-report` | Download combined M9 evaluation + M10 explanation report (`?format=json\|html\|markdown`) with CSP/nosniff/no-store headers |

All validation error responses (`422`) sanitize non-finite floats (`NaN`/`Inf`) into valid RFC 8259 JSON before serialization.

---

## Experiment Lifecycle, Dataset Versions, Model Registry & Reproducibility API (Milestone 12 — `AML-120`)

Mounted in `backend/app/api/lifecycle.py` (39 endpoints; `storage_key` and OS paths strictly omitted; download endpoints set `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, and `Content-Disposition: attachment`):

- **Dataset Versions:** `GET/POST /api/datasets/{dataset_id}/versions`, `GET /api/datasets/{dataset_id}/versions/compare`, `GET/DELETE /api/datasets/{dataset_id}/versions/{version_id}`, `POST /api/datasets/{dataset_id}/versions/{version_id}/restore`, `GET /api/datasets/{dataset_id}/versions/{version_id}/dependencies`
- **Experiment Lifecycle & Portability:** `GET /api/experiments/lifecycle/search`, `GET /api/experiments/versions/compare`, `POST /api/experiments/compare-historical`, `POST /api/experiments/import`, `GET /api/experiments/{experiment_id}/overview`, `POST /api/experiments/{experiment_id}/archive`, `POST /api/experiments/{experiment_id}/restore`, `PATCH /api/experiments/{experiment_id}/metadata`, `POST /api/experiments/{experiment_id}/dataset-version`, `GET /api/experiments/{experiment_id}/timeline`, `GET /api/experiments/{experiment_id}/versions`, `GET /api/experiments/{experiment_id}/lineage`, `GET /api/experiments/{experiment_id}/export`
- **Dependencies, Tags & Notes:** `GET /api/lifecycle/{entity_type}/{entity_id}/dependencies`, `DELETE /api/lifecycle/artifacts/{artifact_source}/{artifact_id}`, `GET/POST /api/lifecycle/{entity_type}/{entity_id}/tags`, `DELETE /api/lifecycle/{entity_type}/{entity_id}/tags/{tag}`, `GET/POST /api/lifecycle/{entity_type}/{entity_id}/notes`, `DELETE /api/lifecycle/notes/{note_id}`
- **Model Registry & Model Cards:** `GET/POST /api/models/registry`, `GET/PATCH /api/models/registry/{model_id}`, `POST /api/models/registry/{model_id}/versions`, `GET /api/models/versions/{version_id}`, `PATCH /api/models/versions/{version_id}/lifecycle`, `PATCH /api/models/versions/{version_id}/notes`, `GET /api/models/versions/{version_id}/integrity`, `GET /api/models/versions/{version_id}/card`, `GET /api/models/versions/{version_id}/lineage`
- **Controlled Reproductions:** `POST /api/reproductions/preflight`, `GET/POST /api/reproductions`, `GET /api/reproductions/{reproduction_id}`, `POST /api/reproductions/{reproduction_id}/verify`

---

## Local Prediction & Model Export API (Milestone 13 — `AML-130`)

Mounted in `backend/app/api/inference.py` (18 endpoints; `storage_key` and host OS paths strictly omitted; download endpoints set `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, and `Content-Disposition: attachment`; arbitrary external `.pkl`/`.joblib` uploads are disabled):

- **Schemas, Single Prediction & Explanations:** `GET /api/models/versions/{version_id}/input-schema`, `POST /api/models/versions/{version_id}/predict`, `POST /api/models/registry/{model_id}/predict`, `POST /api/models/versions/{version_id}/explain-prediction`
- **Batch Prediction & Prediction History:** `POST /api/models/versions/{version_id}/batch-predict/inspect`, `POST /api/models/versions/{version_id}/batch-predict`, `GET /api/predictions`, `GET /api/predictions/{prediction_id}`, `GET /api/predictions/{prediction_id}/status`, `GET /api/predictions/{prediction_id}/results`, `GET /api/predictions/{prediction_id}/download`, `DELETE /api/predictions/{prediction_id}`
- **Model Exports & Integration Examples:** `GET /api/models/versions/{version_id}/export-formats`, `GET /api/models/versions/{version_id}/integration-examples`, `POST /api/models/versions/{version_id}/exports`, `GET /api/model-exports`, `GET /api/model-exports/{export_id}`, `GET /api/model-exports/{export_id}/download`, `DELETE /api/model-exports/{export_id}`
