# ADR-011: Unified Model Evaluation and Comparison Architecture

- **Status:** Accepted
- **Date:** 2026-12-31
- **Task:** `AML-090` (Milestone 9 — Comprehensive Model Evaluation and Comparison)

---

## Context

Milestones 6–8 established a shared supervised training engine (`backend/app/ml_engine/training/`) and automated hyperparameter optimization engine (`backend/app/ml_engine/optimization/`) that produce cross-validation/validation metrics, ranked candidates/trials, and SHA-256-verified internal refitted model pipeline artifacts (`TrainingArtifactStore`).

Milestone 9 requires comprehensive evaluation across both classification and regression—spanning development/validation diagnostics, multi-run compatible model comparison, and controlled final evaluation on the locked held-out test partition—without duplicating metric engines, compromising data leakage boundaries, or introducing paid external APIs or unnecessary libraries.

---

## Decision

1. **Pure Evaluation Package (`backend/app/ml_engine/evaluation/`):**
   - Statically audited to contain zero `fastapi`, `starlette`, `sqlalchemy`, `alembic`, `pickle`, `joblib`, `subprocess`, `eval`, or `exec` usage.
   - Reuses `app.ml_engine.experiments.metrics_registry.METRICS_REGISTRY`, `app.ml_engine.training.classification.metrics.compute_classification_metrics`, `app.ml_engine.training.regression.metrics.compute_regression_metrics`, and `app.ml_engine.training.regression.diagnostics` rather than creating competing metric formulas.
2. **Explicit Evaluation Source & Provenance Tracking:**
   - Every evaluation explicitly tags its source (`training_diagnostics`, `cross_validation`, `out_of_fold`, `validation_partition`, `held_out_test`), dataset checksum, split ID, artifact ID, configuration, observation count, and timestamp.
   - Incompatible sources are never mixed in rankings or leaderboards; held-out test evaluations remain strictly separated from development selection leaderboards.
3. **Controlled Held-Out Test Evaluation & Reuse Tracking:**
   - Final held-out evaluation runs exclusively on a locked, refitted internal model artifact (verified via `TrainingArtifactStore` SHA-256 + DB ownership) with frozen threshold/calibration settings—never refitting preprocessing, estimators, thresholds, or calibrators on test data.
   - Idempotent evaluation fingerprints prevent accidental duplicate runs, while a per-`(dataset_id, split_id)` test-usage query explicitly tracks and warns users whenever the same held-out test partition has been previously evaluated.
4. **Persistence & Bounded Background Execution:**
   - Alembic migration `0006_create_evaluation_tables` adds `model_evaluations` (linked via FKs to datasets, experiments, snapshots, training/optimization runs, and artifacts).
   - Compact summaries live in SQLite; larger bounded diagnostic/error JSON artifacts live in `LocalStorageService("reports")` (never exposing `storage_key` or OS paths in API responses).
   - Heavy evaluations run via isolated subprocesses (`EvaluationJobManager` + `evaluation_worker.py`) matching the M6–M8 background execution pattern, with startup recovery and cancellation.
5. **Zero New Mandatory Dependencies:**
   - All classification curves, calibration diagnostics, bootstrap/paired uncertainty checks, regression residual/Q-Q diagnostics, multi-format reports (JSON, formula-safe CSV, escaped HTML, Markdown), and accessible SVG frontend charts use the existing Python (`numpy`, `scipy`, `scikit-learn`, `pandas`) and React/SVG stack.

---

## Consequences

- **Positive:** Complete statistical honesty, strict leakage prevention, zero dependency bloat, consistent local architecture across M6–M9, and clean extensibility for Milestone 10 (model export, prediction serving, explainability).
- **Trade-offs:** Software tracks and warns about repeated held-out test evaluations across runs, but cannot eliminate human-driven test-set leakage if a user repeatedly alters models after inspecting test scores; this limitation is disclosed transparently in UI, API, and reports.
