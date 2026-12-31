# ADR-012: Explainable Artificial Intelligence (XAI) Architecture

- **Status:** Accepted (Phase 10A & Phase 10B Complete)
- **Date:** 2026-12-31
- **Task:** AML-100 (Milestone 10)

## Context

OpenAutoML needs a comprehensive, leakage-safe, faithful Explainable AI (XAI) subsystem supporting both classification and regression models trained in Milestones 6–8 (`TrainingArtifactStore`, `ClassificationTrainingPipeline`, `RegressionTrainingPipeline`, `TransformedTargetRegressor`). Because Milestone 9 (Comprehensive Model Evaluation and Comparison) is being developed concurrently on a separate branch, Milestone 10 is split into:
- **Phase 10A (Independent Engine & Workspace):** Pure `ml_engine/explainability/` modules, independent API schemas/service/router, independent frontend workspace & SVG visualizations, and report generation—without modifying shared Milestone 9 files, Alembic migrations, `api/router.py`, or `App.jsx`.
- **Phase 10B (Evaluation Integration):** Wiring into Milestone 9 evaluation records, Alembic persistence, background job execution, combined reports, and global navigation once Milestone 9 is merged into `main`.

## Decision

1. **Pure `ml_engine/explainability/` Package:** Keep all XAI logic framework-agnostic (no `fastapi`, `starlette`, `sqlalchemy`, `pickle`, `joblib`, or `subprocess` imports), verified by static AST audit tests.
2. **Authoritative Capability Registry:** Define supported methods (`native_importance`, `linear_coefficients`, `permutation_importance`, `shap`, `lime`, `partial_dependence`, `ice`) with explicit model-family compatibility, output spaces, computational costs, optional dependency checks (`shap`, `lime`), and known limitations.
3. **Reuse Trusted Fitted Artifacts Without Retraining:** Consume verified bundles from `TrainingArtifactStore` (`ClassificationTrainingPipeline` / `RegressionTrainingPipeline` + `TargetLabelManager`). Never refit estimators or accept arbitrary user-uploaded `.pkl`/`.joblib` files.
4. **Leakage-Safe Data Selection:** Use `SplitManifestStore` to restrict default explanation/background data to `train` and `validation` partitions. Held-out `test` observations are never used automatically or for feature/model selection.
5. **Dual Feature Lineage (Original vs. Transformed):** Preserve `input_features_` -> `user_preprocessor_` -> `model_adapter_` -> `output_features_` mappings. Model-agnostic methods (permutation importance, partial dependence, ICE, local/LIME) operate on original input columns via the full pipeline where practical; native/linear/SHAP methods that operate in transformed space preserve exact transformed feature names and only aggregate to original columns when additive and unambiguous.
6. **Honest Output Spaces & Non-Causality:** Explicitly record whether explanations operate in `probability`, `log_odds`, `decision_function`, `raw_prediction`, or `transformed_target` space, and attach non-causality and method-specific limitation disclosures to all outputs and reports.

## Consequences

- **Positive:** Clean modular XAI core developed conflict-free in Phase 10A and integrated smoothly in Phase 10B with Milestone 9 evaluations, Alembic migration `0007`, isolated background worker execution, combined reporting, and global navigation.
- **Trade-offs:** Optional `shap` and `lime` libraries remain runtime-discovered optional dependencies so core installations stay lightweight and Python 3.14-compatible without C-extension breakage.
