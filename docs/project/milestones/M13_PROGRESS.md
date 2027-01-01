# Milestone 13 Progress Tracker (`AML-130`)

- **Milestone:** 13 — Model Export, Prediction and Local Inference
- **Task ID:** `AML-130`
- **Branch:** `feature/aml-130-model-export-prediction`
- **Base Commit (`main`):** `da19963` (Milestones 1–12 verified, merged & pushed; 458 backend tests + 72 frontend tests across 46 files; Alembic head `0009_create_lifecycle_and_registry_tables`)
- **Progress Policy:** Updated inside the same commit as every validated implementation step (no progress-only commits).

---

## Implementation Steps

| Step | Description | Status | Commit | Validation Summary |
| --- | --- | --- | --- | --- |
| 1 | Architecture audit & inference foundation (`ADR-016`) | Completed | `13d375e` | Audited M1–M12 registry, `ClassificationArtifactStore`, M9 predictions, M10 XAI, M11 `job_task_worker`; created `ADR-016`, `app/inference/{__init__,exceptions}.py`, `test_inference_architecture.py` |
| 2 | Registered model resolution & integrity verification | Completed | `e72d9b3` | `app/inference/model_resolver.py` (`RegisteredModelResolver`, `BoundedArtifactModelCache`, alias pinning, archived policy, SHA-256 check, dependency drift warnings; `test_inference_resolver.py` passed) |
| 3 | Prediction input schema derivation from fitted models | Completed | `f7f2542` | `app/inference/input_schema.py` (original vs generated vs transformed features, observed stats, categories, synthetic example, target exclusion; `test_inference_input_schema.py` passed) |
| 4 | Secure prediction input validation | Completed | `b0f308b` | `app/inference/input_validation.py` (scalar/type/NaN/Inf/datetime/length/nullability/extra-column validation, batch row index preservation & explicit column mapping; `test_inference_validation.py` passed) |
| 5 | Shared fitted-pipeline prediction engine (zero-refit) | Completed | `6dacafb` | `app/inference/predictor.py` (zero-refit pipeline execution, exact row ordering, finite checks; `test_inference_predictor.py` passed) |
| 6 | Classification prediction outputs (binary/multiclass, calibration, threshold) | Completed | `6dacafb` | `app/inference/predictor.py` (binary/multiclass label mapping, probability ordering, optional calibrator, threshold enforcement, no fake proba on SVC) |
| 7 | Regression prediction outputs (inverse target transforms, units) | Completed | `6dacafb` | `app/inference/predictor.py` (original target units via inverse transform, negative/zero handling, no silent clipping, no fake intervals) |
| 8 | Evidence-based prediction input & scope warnings | Completed | `72a524b` | `app/inference/warnings.py` (out-of-range, extreme z-score, missing input, unseen category, ignored extra columns, honest non-guarantee notice; `test_inference_warnings.py` passed) |
| 9 | Single prediction API (`POST /api/models/versions/{id}/predict`) | Completed | `b189769` | `schemas/inference.py`, `services/inference_service.py`, `api/inference.py` (single predict by version/preferred alias, input schema, local explanation) |
| 10 | Secure batch prediction CSV/XLSX upload & column mapping | Completed | `03b198d` | `app/inference/batch_prediction.py` (`inspect_uploaded_batch_file`, `stage_batch_prediction`, `load_dataset` reuse, explicit column mapping, zero target requirement) |
| 11 | Bounded chunked batch prediction execution (strict/partial, M11 jobs) | Completed | `03b198d` | `app/inference/batch_prediction.py` + `job_task_worker.py` M11 hook (chunked execution, pinned version, strict/partial policies, row order preserved, temp cleanup; `test_inference_batch.py` passed) |
| 12 | Privacy-aware prediction history & Alembic migration `0010` | Completed | `0e16a84` | `models/inference.py` (`PredictionRun`, `ModelExport`), Alembic `0010`, `repositories/inference_repository.py`, `test_inference_persistence.py` (0009->0010->0009->0010, privacy defaults, file cleanup) passed |
| 13 | Downloadable formula-safe prediction results (CSV/JSON/XLSX) | Completed | `cce6aa1` | `app/inference/result_exporter.py` (CSV/JSON/XLSX, optional input-column opt-in, CSV & XLSX formula-injection neutralization, row ordering, 20 MiB cap; `test_inference_result_export.py` passed) |
| 14 | Local prediction explanations integration (M10 XAI) | Completed | `6c2aa76` | `app/inference/explanations.py` (reuses M10 `ExplainedArtifactContext` & `explain_local_prediction`, zero refit, feature lineage, honest calibration/threshold/target-transform disclosures; `test_inference_explanations.py` passed) |
| 15 | Model export architecture & capability registry | Completed | `7284dcc` | `app/inference/export_registry.py` (4 formats, dynamic capability & limitation matrix, joblib security warnings; `test_inference_export_registry.py` passed) |
| 16 | Portable complete OpenAutoML Model Package export (ZIP) | Completed | `11649bc` | `app/inference/exporter.py` (ZIP with manifest, model card, schemas, configs, env, requirements, README, fitted_pipeline.joblib, examples, checksums.json; zero raw data/secrets/OS paths) |
| 17 | Trusted Python pipeline export with security guidance | Completed | `11649bc` | `app/inference/exporter.py` (full preprocessing + estimator bundle, explicit pickle/joblib trust boundary warning) |
| 18 | Optional ONNX export & compatibility gating | Completed | `7284dcc` | `app/inference/onnx_export.py` (runtime availability check, refuses silently dropping preprocessing/target-transforms/calibration, clean `OnnxExportUnavailableError`) |
| 19 | Export prediction parity verification | Completed | `11649bc` | `app/inference/parity.py` (synthetic probes without held-out reuse, numerical & label parity verification across classification & target-transformed regression; `test_inference_exports.py` passed) |
| 20 | Generated integration examples (Python/pandas/requests/curl/ONNX) | Completed | `7284dcc` | `app/inference/examples_gen.py` (schema-exact syntactically verified Python, pandas, requests, curl & optional ONNX examples + README, synthetic inputs only) |
| 21 | Export background job management via M11 `UnifiedJobRuntime` | Completed | `11649bc` | `ModelExportService` (`stage_export`/`execute_staged_export`) wired into `job_task_worker.py` (`task_kind="model_export"`) + SHA-256 download verification |
| 22 | Local prediction & model export REST APIs | Completed | `b189769` | `api/inference.py` (18 endpoints mounted in `api/router.py`, M11 background batch & export jobs, safe download headers, privacy defaults; `test_inference_api.py` passed) |
| 23 | Frontend Prediction Workspace (`#/predictions`) | Completed | `fd82496` | `services/inferenceApi.js`, `PredictionWorkspacePage.jsx` (`#/predictions`, Dashboard link, model/version selector) |
| 24 | Frontend dynamic schema-driven single prediction form | Completed | `fd82496` | `SinglePredictionForm.jsx` (numerical/categorical/boolean/datetime/text controls, null flags, opt-in raw retention, synthetic example) |
| 25 | Frontend classification prediction results & probability chart | Completed | `fd82496` | `PredictionResultView.jsx` (SVG probability bar chart, threshold & probability-source notices, no fake confidence, local explanation trigger) |
| 26 | Frontend regression prediction results visualization | Completed | `fd82496` | `PredictionResultView.jsx` (original-unit value, target units, transform disclosure, no fake intervals; `PredictionWorkspacePage.test.jsx` passed) |
| 27 | Frontend batch prediction workflow & Job Center monitoring | Completed | `9b8e982` | `BatchPredictionPanel.jsx` (CSV/XLSX inspect, explicit column mapping, strict/partial policies, M11 Job Center link, paginated preview, CSV/JSON/XLSX downloads; `BatchPredictionPanel.test.jsx` passed) |
| 28 | Frontend Model Export workspace integrated in Model Registry | Completed | `c55e75d` | `ModelExportPanel.jsx` integrated into `ModelRegistryPage.jsx` (format capability matrix, ONNX unavailability reasons, parity verification, package downloads, tabbed integration examples; `ModelExportPanel.test.jsx` & `ModelRegistryPage.test.jsx` passed) |
| 29 | Frontend prediction & export history views | Completed | `316111c` | `InferenceHistoryPanel.jsx` integrated into `PredictionWorkspacePage.jsx` (filterable/paginated prediction & export history, privacy retention labels, downloads, delete; 50/50 frontend test files, 77/77 tests passed) |
| 30 | Inference performance & bounded artifact caching benchmarks | Completed | `4af65c8` | `test_inference_performance.py` (`cold=3.72ms`, `warm_cache=0.22ms`, `single_mean=5.59ms`, `single_p95=5.75ms`, `concurrent_80=640.98ms`, `batch_2000=74.96ms / 26,680 rows/s`, `zip_export+parity=36.46ms`); fixed honest passthrough `not_imputed` schema detection in `input_schema.py` & export response field alignment in `ModelExportPanel`/`InferenceHistoryPanel` |
| 31 | Security & privacy audit regression tests | Completed | `d763888` | `test_inference_security.py` passed; hardened `inference_service.py` to strip raw input strings from persisted `warnings_summary_json` when `retain_raw_inputs=False` & hardened `batch_prediction.py` to translate `DatasetError` to clean 400/422 with temp cleanup; verified AST purity, formula neutralization, headers, zero host-path leakage, archived 409 block, and tamper-before-load rejection |
| 32 | Machine learning reliability & training-inference parity audit | Completed | `960718f` | `test_inference_ml_reliability.py` (zero-refit enforcement, arbitrary feature order parity, binary threshold enforcement, preferred-alias immutability on staged batch runs, multiclass probability sum/argmax parity, LinearSVC non-probability honesty, log1p regression original-unit inverse transform, ZIP export parity <= 1e-5, ONNX refusal, artifact immutability) |
| 33 | Complete backend & frontend quality gates (M1–M13) | Completed | `c850ad1` | Backend: `480 passed` (`pytest -q`), `ruff check .` clean, `ruff format --check .` (539 files), `alembic heads` (`0010`), `pip check` clean; Frontend: `50/50` test files (`77/77` tests), `eslint .` clean, `vite build` succeeded |
| 34 | End-to-end verification (classification, multiclass, regression, batch, export, parity, restart) | Completed | `c850ad1` | `test_inference_e2e.py` passed (binary + multiclass + log1p regression, local explanation, mapped CSV M11 background batch, XLSX batch, ZIP `checksums.json`, standalone `examples/predict.py` subprocess execution, full FastAPI restart persistence & alias independence) |
| 35 | Final documentation & 36-section Milestone 13 report | Completed | _in this commit_ | Created `docs/features/model-export-and-prediction.md`; updated `README.md`, `CHANGELOG.md`, `docs/architecture/{system-architecture,api-design,database-design}.md`, `docs/security/{security-requirements,threat-model}.md`, `docs/project/{roadmap,milestone-status}.md`, and `M13_PROGRESS.md` |

---

## Known Blockers
- None. `onnx`/`skl2onnx`/`onnxruntime` are not installed in the base environment; optional ONNX export will dynamically detect availability and degrade gracefully without blocking core functionality.

## Important Architecture Decisions
- **ADR-016:** Pure `backend/app/inference/` domain layer + `ClassificationArtifactStore` reuse + `job_task_worker.py` M11 integration + additive Alembic migration `0010_create_inference_and_export_tables`.

## Next Implementation Action
- **Milestone 13 Complete (Ready for Human Review):** All 35 implementation steps validated and committed on `feature/aml-130-model-export-prediction`. Awaiting developer review and authorization before merging into `main` or pushing to `origin`.
