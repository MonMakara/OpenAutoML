# Model Export, Local Prediction & Inference (`AML-130` — Milestone 13)

Milestone 13 turns OpenAutoML's registered fitted models into practical, integrity-verified local prediction and portable model export workflows—strictly within OpenAutoML's **trusted local single-user** security boundary.

> **Security & Trust Model Notice:** OpenAutoML currently supports **trusted local single-user operation only** (no authentication, RBAC, or public network serving). Arbitrary external `.pkl`/`.joblib` model binary upload/import is strictly disabled. Exported Python `.joblib` artifacts can execute arbitrary code when deserialized and must be loaded **only** from trusted OpenAutoML runs you control; SHA-256 checksums verify integrity against accidental corruption or modification, never untrusted pickle safety.

---

## Key Capabilities

### 1. Trusted Registered Model Resolution & Bounded Caching
- Resolves models exclusively from trusted OpenAutoML registry versions (`model_version_id`), registered model `preferred` alias / version numbers, or internal artifact references (`backend/app/inference/model_resolver.py`).
- Verifies SHA-256 artifact integrity **before** any `joblib.load()`—including cache invalidation if an underlying file changes or is tampered with on disk.
- Blocks `archived` model versions by default (`HTTP 409`) unless explicitly opted in (`allow_archived=True`).
- Accelerates repeated local requests with a thread-safe `BoundedArtifactModelCache` keyed by `(artifact_source, artifact_id, sha256_checksum)`.
- Surfaces dependency drift warnings when runtime package versions differ from artifact capture metadata.

### 2. Schema-Driven Single-Record Prediction & Input Warnings
- Automatically derives `PredictionInputSchema` from the fitted pipeline (`backend/app/inference/input_schema.py`), distinguishing original input features from generated/encoded estimator features, excluding the target column, inspecting actual pipeline imputers honestly (reporting `not_imputed` / `nullable=False` when a passthrough pipeline cannot accept missing values), and synthesizing metadata-only example payloads without exposing private training rows.
- Validates every single record strictly (`backend/app/inference/input_validation.py`): rejects wrong types, `NaN`/`Infinity`, NUL bytes, oversized strings, and unknown fields (`extra_columns_policy="reject_unknown"`).
- Executes fitted pipelines with **zero refitting** (`backend/app/inference/predictor.py`):
  - **Binary & Multiclass Classification:** Original class labels, aligned probability distributions, genuine calibrators where attached, explicit decision threshold enforcement, and honest `probabilities=None` + `decision_score` for non-probabilistic models like `LinearSVC`.
  - **Regression:** Predictions returned in original target units via fitted inverse target transforms (`log`, `log1p`, `standard_scale`, `yeo_johnson`, `box_cox`) with zero silent clipping and zero fabricated prediction intervals.
- Attaches advisory, evidence-based warnings (`backend/app/inference/warnings.py`): out-of-range numerical values, extreme z-scores (`> 5`), missing inputs, unseen categories, ignored extra columns, and an explicit non-guarantee disclosure.

### 3. Local Prediction Explanations (M10 XAI Reuse)
- `POST /api/models/versions/{version_id}/explain-prediction` reuses Milestone 10's `build_artifact_context` and `explain_local_prediction` with zero refitting, development-only background via `SplitManifestStore.load_verified`, dual original-to-transformed feature lineage, and transparent calibration/threshold/target-transform output-space disclosures.

### 4. Bounded Chunked Batch Prediction & Formula-Safe Downloads
- Inspects CSV/XLSX batch files (`POST /api/models/versions/{version_id}/batch-predict/inspect`) using existing `load_dataset` size/row/column/XLSX zip-bomb guards without requiring a target column.
- Supports explicit column mapping (`{source_col: model_feature}`), `strict` vs. `partial` row failure policies, chunked inference pinned to an immutable `model_version_id` + `artifact_checksum` (immune to mid-run `preferred` alias changes), row-order preservation, immediate temporary input cleanup, and M11 `UnifiedJobRuntime` background execution (`task_kind="batch_prediction"`).
- Exports downloadable results (`GET /api/predictions/{prediction_id}/download?format=csv|json|xlsx`) with opt-in original input columns and spreadsheet formula neutralization (`=`, `+`, `-`, `@`) across **both** CSV and XLSX downloads (`20 MiB` cap, `nosniff`, `no-store`, `attachment`).

### 5. Privacy-Aware Prediction History (`Alembic 0010`)
- Persists `prediction_runs` and `model_exports` via Alembic migration `0010_create_inference_and_export_tables`.
- Defaults to `retain_raw_inputs=False`: raw feature values are excluded from `result_summary_json` AND stripped from persisted `warnings_summary_json` unless the user explicitly opts in.
- API responses omit all internal `storage_key`s and OS filesystem paths; deleting a prediction or export cleans up stored local artifacts safely.

### 6. Portable Model Exports, Parity Verification & Integration Examples
- Dynamic capability registry (`backend/app/inference/export_registry.py`) across 4 formats:
  1. `openautoml_package` (`.zip`): Complete deterministic package containing `manifest.json`, `model_card.{json,md}`, `input_schema.json`, `output_schema.json`, `environment.json`, `requirements.txt`, `README.md`, `model/fitted_pipeline.joblib`, `examples/{predict.py,batch_predict.py,api_requests.py,curl_examples.sh,sample_input.json}`, and `checksums.json` (SHA-256 of every member) with zero raw training data, secrets, or host OS paths.
  2. `python_pipeline` (`.zip`): Trusted scikit-learn/OpenAutoML fitted pipeline bundle + schema/manifest/README + security guidance.
  3. `onnx` (optional): Runtime-gated (`onnx`/`skl2onnx`/`onnxruntime` detection); refuses silently dropping custom preprocessing, target transforms, or post-hoc calibration.
  4. `metadata_only` (`.json`): Non-executable metadata, model card, schemas, environment snapshot, and API examples.
- Verifies numerical and label prediction parity (`backend/app/inference/parity.py`) on synthetic schema-derived probes (never accessing held-out test sets) before marking Python exports `verified`.
- Generates syntactically validated integration examples (`backend/app/inference/examples_gen.py`) using synthetic metadata-only inputs.
- Supports M11 `UnifiedJobRuntime` background export jobs (`task_kind="model_export"`) and SHA-256 verification on download.

### 7. Frontend Workspaces
- **Local Prediction Workspace (`#/predictions`):** Model & immutable version selector, dynamic schema-driven `SinglePredictionForm`, classification SVG probability bar chart & regression `PredictionResultView`, one-click local explanation, `BatchPredictionPanel` (inspect -> map -> M11 Job Center monitor -> paginated preview -> CSV/JSON/XLSX download), and filterable/paginated `InferenceHistoryPanel`.
- **Model Export Workspace (`ModelExportPanel` inside `#/models`):** Export format capability matrix, explicit ONNX unavailability reasons, parity verification results, package downloads, and tabbed integration code examples.

---

## Verified Performance Benchmarks (`[M13 BENCH]`)

Measured in `backend/tests/test_inference_performance.py` (`RandomForestClassifier(n_estimators=25)` on local CPU):

- **Cold artifact load + SHA-256 verification:** `3.72 ms`
- **Warm bounded cache hit:** `0.2194 ms`
- **Single-record prediction (50 runs):** `5.59 ms` mean / `5.75 ms` p95
- **8-thread concurrent inference (80 predictions):** `640.98 ms`
- **2,000-row chunked batch prediction (CSV -> 250-row chunks -> persisted results):** `74.96 ms` (`26,679.9 rows/s`)
- **Portable ZIP package export + SHA-256 + parity verification:** `36.46 ms`

---

## Known Limitations

- Optional ONNX export requires installing `onnx`, `skl2onnx`, and `onnxruntime` and is currently restricted to pipelines without custom `TabularPreprocessor` steps, regression target transforms, or post-hoc calibration.
- Local prediction endpoints are single-user local APIs only; multi-user authentication, authorization, and rate limiting belong to future milestones.
- Regression predictions are point predictions only; prediction intervals are intentionally not fabricated.
