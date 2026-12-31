# Model Evaluation and Comparison (`AML-090` / Milestone 9)

OpenAutoML provides a unified, statistically honest, leakage-safe **Model Evaluation and Comparison** system for both **Classification** (binary and multiclass) and **Regression**. It works seamlessly across **Standard Training runs** (Milestones 6–7), **Hyperparameter Optimization runs** (Milestone 8), and **locked refitted model artifacts** without ever modifying the original uploaded dataset or refitting preprocessing on evaluation partitions.

---

## 1. Core Principles & Evaluation Source Management

Every metric, chart, comparison table, and report carries an explicit `evaluation_source` (`backend/app/ml_engine/evaluation/sources.py`):

- `cross_validation` — aggregated cross-validation development metrics (per-fold mean/SD)
- `out_of_fold` — out-of-fold development predictions (repeated CV explicitly deduplicated or flagged for observation dependence)
- `validation_partition` — independent holdout validation partition (for 3-way splits)
- `training_diagnostics` — training-partition fit diagnostics only (strictly blocked from model selection, threshold optimization, or calibration fitting)
- `held_out_test` — controlled final evaluation on the locked held-out test partition

**Anti-Leakage Governance Rules:**
- Partition indices are loaded from SHA-256-verified `SplitManifestStore` manifests and checked for zero overlap across train/validation/test.
- `held_out_test` and `training_diagnostics` are strictly **blocked** (`EvaluationSourceError`) from model selection, hyperparameter tuning, decision threshold optimization, and probability calibrator fitting.
- Evaluation invokes ONLY `.transform()` / `.predict()` / `.predict_proba()` / `.decision_function()` on SHA-256-verified internal artifacts — `.fit()` is never called.

---

## 2. Classification Evaluation

- **Detailed Classification Report (`classification_report.py`):** Accuracy, Balanced Accuracy, Precision, Recall, F1, Specificity (binary), Matthews Correlation Coefficient (MCC), Cohen's Kappa, ROC-AUC, PR-AUC (Average Precision), and Log Loss, with explicit metric definitions, optimization direction, averaging (`binary` / `macro` / `micro` / `weighted`), per-class precision/recall/F1/specificity/support, and transparent zero-division handling.
- **Confusion Matrix (`classification_cm.py`):** Raw counts plus row-normalized (`true`), column-normalized (`pred`), and global-normalized (`all`) matrices; binary TP/TN/FP/FN breakdown; missing-class warnings; and deterministic display capping at `MAX_CONFUSION_CLASSES = 30`.
- **ROC & AUC Analysis (`roc_analysis.py`):** Binary and multiclass One-vs-Rest (OvR) ROC curves with exact full-data AUC (`macro_auc` and `weighted_auc`), explicit score-source provenance (`predict_proba` vs `decision_function`), single-class guards, and bounded curve display points (`<= 250`).
- **Precision-Recall Analysis (`pr_analysis.py`):** Binary and multiclass OvR PR curves distinguishing **Average Precision (AP)** from **reversed-recall trapezoidal PR-AUC**, empirical prevalence baselines, and imbalance guidance.
- **Probability Calibration (`calibration.py`):** Reliability curves, binary & multiclass Brier (1950) scores, Expected Calibration Error (ECE), and log loss restricted strictly to genuine probabilities (`predict_proba`, never raw `decision_function`). Includes development-only `DevelopmentProbabilityCalibrator` (sigmoid / isotonic) blocking `held_out_test`.
- **Threshold Analysis (`threshold_analysis.py`):** Vectorized $O(N \log N + G \log N)$ binary threshold sweep (`F1`, `Youden J`, `Balanced Accuracy`, `Precision@Recall`) with selection controls automatically disabled (`selection_allowed=False`) on `held_out_test` and `training_diagnostics`.
- **Error Diagnostics (`classification_errors.py`):** False positive / false negative summaries, top confused class pairs, confidence-sorted bounded error examples (`<= 200`), sensitive column redaction (`password`, `email`, `ssn`, `token`, etc.), and explicit non-causal disclaimers.

---

## 3. Regression Evaluation

- **Comprehensive Regression Metrics (`regression_metrics.py`):** All 10 metrics (`rmse`, `mae`, `mse`, `r2`, `median_ae`, `explained_variance`, `mape`, `smape`, `msle`, `rmsle`) computed strictly in **original target units** (including automatic inverse-transform when a `log1p`/Box-Cox/Yeo-Johnson target transform was used during training). Negative $R^2$ is preserved visibly; undefined domain metrics (`mape` at zero target, `r2` on constant target, `msle`/`rmsle` on negative values) return explicit `null` values with clear reasons.
- **Comprehensive Residual Diagnostics (`regression_residuals.py`):** Defines `Residual = Actual - Predicted`. Computes exact full-dataset residual and absolute-error summaries (mean, median, SD, Q1/Q3/IQR, P05/P95), Tukey box-plot whiskers & outlier counts, histograms, and deterministic uniformly strided scatter plots (`<= 500` points) clearly labeled as sampled for display.
- **Advanced Regression Diagnostics (`regression_advanced.py`):** Normal Q-Q plot with explicit non-OLS caveat, observation/chronological residual plots, target quantile range error breakdown, compatible feature-group error breakdown, and bounded top-K largest errors (`<= 25`).

---

## 4. Generalization, Uncertainty, Baselines, Comparison & Insights

- **Generalization Diagnostics (`generalization.py`):** Direction-aware train/CV/validation/held-out performance gaps, fold stability summaries, and cautious measurement-backed warnings.
- **Supported Uncertainty Summaries (`uncertainty.py`):** CV fold dispersion deliberately omits naive normal confidence intervals (correlated overlapping folds) and flags repeated-CV dependence and optimization selection bias. Seeded percentile bootstrap CIs are gated strictly to non-grouped, non-chronological partitions with $n \ge 20$. Paired Wilcoxon signed-rank comparisons include explicit assumption notes.
- **Baseline Performance Analysis (`baseline.py`):** Direction-aware absolute delta against `DummyClassifier` / `DummyRegressor`; suppresses misleading relative percentage lift when baselines are zero or signed (e.g., $R^2$, MCC, Kappa); reports duration ratios and deployment caveats.
- **Unified Compatible Model Comparison (`comparison.py`):** Normalizes candidates and trials from standard training runs, hyperparameter optimization runs, and persisted evaluations. Partitions entries strictly by comparability tuple (`dataset_id`, `dataset_checksum`, `target_column`, `problem_type`, `evaluation_source`, `split_id`, `cv_strategy`, `cv_n_splits`, `averaging`, `positive_label`, `n_observations`) so incompatible runs are **never silently ranked together**. Excludes failed/ineligible candidates, keeps baselines visible separately, and separates `held_out_test` evaluations from development selection leaderboards.
- **Evidence-Based Insights (`insights.py`):** Deterministic, measurement-backed observations across classification, regression, calibration, generalization, and held-out test reuse — zero external or paid AI APIs.

---

## 5. Controlled Final Held-Out Evaluation Workflow & Test-Set Reuse

1. Users inspect prior held-out test usage via `GET /api/evaluations/test-usage?dataset_id=...&split_id=...` (or `#/evaluations/final`).
2. Submitting a `held_out_test` evaluation (`POST /api/evaluations`) requires `confirmed_final_evaluation=True`; unconfirmed requests are rejected (`422`).
3. Equivalent evaluation requests are idempotently deduplicated by SHA-256 `idempotency_fingerprint`, returning `200 OK` (`reused_existing=True`) instead of duplicating records.
4. Completed `held_out_test` evaluations are permanently marked `is_immutable=True` in SQLite (`model_evaluations`, Alembic migration `0006`); `SQLAlchemyEvaluationRepository.update_fields()` blocks overwriting immutable records.
5. Evaluating multiple distinct models on the same `(dataset_id, split_id)` held-out partition is tracked across all runs and surfaces an explicit statistical reuse warning because repeated test evaluation introduces optimistic selection bias.

---

## 6. Persistence, Background Execution & Downloadable Reports

- **Persistence (`models/evaluation.py`, Alembic `0006`):** Stores structured evaluation metadata, summary metrics, insights, reuse summaries, and immutability flags in `model_evaluations`. Bounded large diagnostic JSON payloads (`<= 10 MiB`) are stored under `LocalStorageService("reports")` with `diagnostics_storage_key` strictly omitted from all API responses.
- **Background Execution (`evaluation_worker.py`, `evaluation_executor.py`):** Executes evaluations in isolated local worker subprocesses (`OMP_NUM_THREADS=1`, bounded concurrency, cooperative/signal cancellation, and startup interrupted-job recovery wired into `app/main.py` lifespan).
- **Multi-Format Reports (`reports.py`, `GET /api/evaluations/{id}/report?format=json|csv|html|markdown`):**
  - **JSON:** Canonical 16-section schema (`allow_nan=False`, zero raw dataset rows).
  - **CSV:** Formula-injection neutralized (`=`, `+`, `-`, `@`, `\t`, `\r` prefixed with `'`).
  - **HTML:** Printable summary with full HTML entity escaping, `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, and strict `Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'`.
  - **Markdown:** Structured human-readable summary preserving `evaluation_source` and governance disclaimers.

---

## 7. Security Boundaries & Resource Limits

- Pure `backend/app/ml_engine/evaluation/**` is statically AST-audited for zero `eval`/`exec`/`compile`/`__import__`/`pickle`/`joblib`/`subprocess`/`fastapi`/`starlette`/`sqlalchemy`/`requests`/`urllib`/`socket` imports or calls.
- Internal `.joblib` artifacts are verified by SHA-256 digest before deserialization; tampered artifacts transition evaluations cleanly to `failed` with host filesystem paths redacted from persisted error messages.
- Incompatible diagnostic endpoints (e.g., `/residuals` on classification, `/roc` on regression) return HTTP `422`.
- Bounded payload caps: `MAX_CURVE_POINTS = 250`, `MAX_DIAGNOSTIC_SAMPLES = 500`, `MAX_ERROR_EXAMPLES = 200`, `MAX_CONFUSION_CLASSES = 30`, `MAX_REPORT_BYTES = 10 MiB`.

---

## 8. Frontend Workspaces

- **Evaluation History (`#/evaluations`):** Filterable, paginated evaluation history with evaluation-source & immutable badges and direct links to detail views and multi-format reports (`EvaluationHistoryPage.jsx`).
- **Unified Evaluation Workspace (`#/evaluations/<id>`):** Live polling, metadata/provenance header, reuse warnings, insights, generalization/baseline/uncertainty summaries, multi-format report downloads, and task-aware **Classification** (`ClassificationEvaluationDashboard.jsx`) or **Regression** (`RegressionEvaluationDashboard.jsx`) SVG dashboards.
- **Model Comparison Dashboard (`#/evaluations/compare`):** Cross-run comparison across training runs, optimization runs, and persisted evaluations with strict comparability group separation (`ModelComparisonPage.jsx`).
- **Final Held-Out Evaluation Review (`#/evaluations/final`):** Pre-submission test-usage inspection and mandatory confirmation checkbox gate (`FinalEvaluationReviewPage.jsx`).

---

## 9. Known Limitations & Milestone 10 Integration Path

- **Scope Boundary:** Explainability (SHAP, LIME, permutation feature importance, PDP/ICE, counterfactuals), external model export (`GET /api/models/{id}/download`), and public single/batch prediction serving (`POST /api/models/{id}/predict`) are intentionally deferred to **Milestone 10+**.
- **Trust Model:** Local single-user deployment only (`127.0.0.1`); authentication, multi-user authorization, and rate limiting are deferred to post-v1.0.
- **Milestone 10 Integration:** Milestone 10 explainability and export/prediction modules will consume the locked `TrainingArtifact` / `OptimizationArtifact` IDs, SHA-256 verification flow, `EvaluationProvenance` metadata, and immutable `ModelEvaluation` records established here.
