# Explainable Artificial Intelligence (XAI) (Milestone 10 / `AML-100`)

OpenAutoML provides a pure, leakage-safe, and faithful **Explainable AI (XAI)** subsystem (`backend/app/ml_engine/explainability/`) supporting both Classification and Regression pipelines trained in Milestones 6–8 and evaluated in Milestone 9.

---

## 1. Supported Explanation Methods & Compatibility

| Method | ID | Scope | Compatible Models | Optional Dep |
| --- | --- | --- | --- | --- |
| **Model-Native Importance** | `native_importance` | Global | Tree & ensemble models exposing `feature_importances_` | Core |
| **Linear Coefficients** | `linear_coefficients` | Global | Linear models & linear-kernel `svc`/`svr` exposing `coef_` | Core |
| **Permutation Importance** | `permutation_importance` | Global | Model-agnostic (all non-baseline models) | Core |
| **SHAP** | `shap` | Global & Local | `TreeExplainer`, `LinearExplainer`, bounded `KernelExplainer` | Optional (`shap`) |
| **LIME** | `lime` | Local | Model-agnostic local linear surrogate (tabular) | Optional (`lime`) |
| **Partial Dependence (PDP)** | `partial_dependence` | Global | Model-agnostic (1D numeric/categorical, 2D numeric) | Core |
| **ICE** | `ice` | Global | Model-agnostic (numerical features, optional c-ICE centering) | Core |

Optional packages (`shap`, `lime`) are discovered at runtime; OpenAutoML operates normally when they are absent.

---

## 2. Trust Boundaries, Leakage Prevention & Honesty

- **Zero Retraining:** Explanations consume verified `TrainingArtifactStore` bundles (`ClassificationTrainingPipeline` / `RegressionTrainingPipeline`) without refitting. Arbitrary `.pkl`/`.joblib` uploads are never accepted.
- **Held-Out Test Isolation:** `SplitManifestStore` restricts default background and explanation samples to `train` and `validation` partitions. Held-out `test` row indices are rejected for development explanations.
- **Output-Space Honesty:** Explicitly distinguishes `probability`, `log_odds`, `decision_function`, `raw_prediction`, and `transformed_target` (e.g., `log1p`). Probabilities are never fabricated for estimators without `predict_proba` (such as `SVC(probability=False)`).
- **Milestone 9 Calibration & Threshold Disclosures:** When linked to a Milestone 9 `ModelEvaluation` (`evaluation_id`), XAI explicitly discloses when post-hoc probability calibration or a custom decision threshold (`!= 0.5`) was applied in evaluation, rather than silently claiming to explain calibrated or thresholded decisions.
- **Non-Causal Governance:** All outputs and reports include explicit `NON_CAUSAL_DISCLAIMER` notices.

---

## 3. Feature Lineage & Resource Bounds

- `feature_mapping.py` traces `output_features_` through `model_adapter_` and `user_preprocessor_` back to `input_features_`, preserving multi-source engineered interactions separately from single-source encoded components.
- Resource limits: `background_sample_size <= 500`, `explain_sample_size <= 500`, `permutation_repeats <= 20`, `pdp_grid_resolution <= 50`, `ice_max_curves <= 100`, `lime_num_samples <= 2000`.

---

## 4. Persistence, Background Execution & REST API

- **Alembic Migration `0007`:** Adds `explainability_runs` table (`models/explainability.py`, `repositories/explainability_repository.py`); large section payloads are stored in `LocalStorageService("reports")` with SHA-256 verification.
- **Background Execution:** `ExplainabilityJobManager` (`explainability_executor.py`) & `explainability_worker.py` support non-blocking execution (`background=True`), cancellation, and startup interrupted-run recovery in `app/main.py`.
- **Endpoints (`backend/app/api/explainability.py`):**
  - `GET /api/explainability/methods`
  - `POST /api/explainability/runs`, `GET /api/explainability/runs`
  - `GET /api/explainability/runs/{run_id}`, `/status`, `/importance`, `/shap`, `/partial-dependence`, `/ice`
  - `POST /api/explainability/runs/{run_id}/cancel`
  - `POST /api/explainability/local`
  - `GET /api/explainability/runs/{run_id}/export?format=json|csv|html|markdown`
  - `GET /api/explainability/runs/{run_id}/combined-report?format=json|html|markdown`

---

## 5. Out-of-Scope Boundaries

- Automated causal inference, fairness certification, counterfactual generation, automated test-set feature selection, and public prediction serving (deferred to Milestone 11+).
