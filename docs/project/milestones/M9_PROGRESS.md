# Milestone 9 Progress Tracker (`AML-090`)

- **Milestone:** 9 — Comprehensive Model Evaluation and Comparison
- **Task ID:** `AML-090`
- **Branch:** `feature/aml-090-model-evaluation`
- **Base Commit (`main`):** `8f6d91b` (Milestones 1–8 verified & merged)
- **Progress Policy:** Updated inside the same commit as every validated implementation step (no progress-only commits).

---

## Implementation Steps

| Step | Description | Status | Commit | Validation Summary |
| --- | --- | --- | --- | --- |
| 1 | Repository audit & unified evaluation architecture (`ADR-011`) | Completed | `f53972c` | `ml_engine/evaluation/{__init__,common,exceptions}.py`, `ADR-011`, `test_ml_evaluation_architecture.py` |
| 2 | Evaluation source management & provenance tracking | Completed | `2e7f3b4` | `sources.py` (`EvaluationProvenance`, partition overlap checks, purpose guards, repeated-CV dedup) |
| 3 | Trusted pipeline prediction & artifact integration | Completed | `e43dbd9` | `predictions.py` (schema/checksum verification, classification proba/decision/threshold + regression original units) |
| 4 | Controlled final held-out test evaluation & reuse tracking | Completed | `effa5ab` | `held_out.py` (confirmation gate, zero refitting guard, idempotency fingerprint, prior test-usage tracking) |
| 5 | Classification confusion matrices (raw & normalized) | Completed | `b0efdba` | `classification_cm.py` (raw/true/pred/all, binary TP/TN/FP/FN, missing classes & display cap) |
| 6 | Detailed classification reports (per-class & averages) | Completed | `d6943d9` | `classification_report.py` (metric envelopes, per-class precision/recall/F1/specificity, macro/micro/weighted/binary, zero-div transparency) |
| 7 | ROC curves & AUC analysis (binary & multiclass OvR) | Completed | `b957e33` | `roc_analysis.py` (binary & OvR multiclass ROC, macro/weighted AUC, decision-score provenance, single-class guard) |
| 8 | Precision-Recall curves & Average Precision analysis | Completed | `294730b` | `pr_analysis.py` (binary & OvR PR curves, AP vs trapezoidal PR-AUC distinguished, prevalence baselines) |
| 9 | Probability calibration analysis & dev-only calibrator fitting | Completed | `70c620b` | `calibration.py` (reliability diagrams, binary/multiclass Brier, ECE, log loss, dev-only sigmoid/isotonic calibrator) |
| 10 | Development-only binary threshold analysis & selection | Completed | `a91cb69` | `threshold_analysis.py` (trade-off sweep, F1/Youden/BalAcc/Prec@Rec selection, strict held-out test block) |
| 11 | Bounded classification error & misclassification diagnostics | Completed | `28f5a61` | `classification_errors.py` (FP/FN counts, top confused pairs, confidence-sorted bounded examples, sensitive redaction) |
| 12 | Comprehensive regression metrics envelope | Completed | `2bb9a59` | `regression_metrics.py` (10 metrics in original units, negative R² preserved, percentage/constant/non-finite guards) |
| 13 | Comprehensive regression residual diagnostics | Completed | `0a0517f` | `regression_residuals.py` (exact full-data residual/AE stats, box plot, histograms, deterministic sampled scatters) |
| 14 | Advanced regression diagnostics (Q-Q, order, range, feature groups) | Completed | `337fe3d` | `regression_advanced.py` (Q-Q with non-OLS caveat, order/chronological residuals, target ranges, feature groups, top errors) |
| 15 | Overfitting & generalization diagnostics | Completed | `8ada530` | `generalization.py` (direction-aware train/CV/val/test gaps, fold stats & cautious measurement-backed warnings) |
| 16 | Uncertainty & statistical comparison summaries | Completed | `1ab1fbb` | `uncertainty.py` (CV dispersion without naive CIs, independent bootstrap CIs, paired Wilcoxon with assumptions) |
| 17 | Baseline performance analysis (`DummyClassifier`/`DummyRegressor`) | Completed | `7c2f6c1` | `baseline.py` (direction-aware absolute delta, signed/zero relative-% guard, duration ratio, deployment caveat) |
| 18 | Unified compatible model comparison engine | Completed | `350001e` | `comparison.py` (strict comparability partitioning across training & optimization runs, deterministic ranking, held-out separated) |
| 19 | Deterministic evidence-based evaluation insights | Completed | `457e0b9` | `insights.py` (evidence-backed classification, regression, calibration, generalization & reuse insights) |
| 20 | Evaluation persistence & Alembic migration `0006` | Completed | `83ed098` | `models/evaluation.py`, `0006_create_evaluation_tables.py`, `evaluation_repository.py` (immutability, idempotency, reuse lookup) |
| 21 | Bounded background evaluation worker & recovery | Completed | `6786f37` | `evaluation_worker.py`, `evaluation_executor.py`, `main.py` lifespan recovery & subprocess test passed |
| 22 | Model Evaluation REST API endpoints | Completed | `278efcb` | `schemas/evaluation.py`, `evaluation_service.py`, `api/evaluation.py` (17 endpoints, idempotency, compare, 4 report formats) |
| 23 | Frontend unified Model Evaluation Workspace | Completed | `fbbf3ba` | `evaluationApi.js`, `EvaluationWorkspacePage.jsx`, routes & Dashboard link, Vitest + ESLint + build passed |
| 24 | Frontend Classification Evaluation Dashboard | Completed | `db3c20c` | `ClassificationEvaluationDashboard.jsx` (metrics, per-class report, CM heatmap, ROC/PR/Cal/Threshold SVGs, errors) & Vitest passed |
| 25 | Frontend Regression Evaluation Dashboard | Completed | `799f267` | `RegressionEvaluationDashboard.jsx` (10 metrics, negative R², residual/Q-Q SVGs, histograms, target ranges, top errors) & Vitest passed |
| 26 | Frontend Comprehensive Model Comparison Dashboard | Completed | `b095a5d` | `ModelComparisonPage.jsx` on `#/evaluations/compare` (compatible groups, charts, separate held-out reports) & Vitest passed |
| 27 | Frontend Controlled Final Held-Out Evaluation Workflow | Completed | `70fa5d8` | `FinalEvaluationReviewPage.jsx` on `#/evaluations/final` (prior test usage check, confirmation checkbox gate) & Vitest passed |
| 28 | Downloadable multi-format evaluation reports (JSON/CSV/HTML/MD) | Completed | `7db9502` | `reports.py` (16-section JSON, formula-safe CSV, HTML-escaped printable HTML, Markdown) |
| 29 | Frontend Evaluation History Workspace | Completed | `574fed4` | `EvaluationHistoryPage.jsx` on `#/evaluations` (filters, pagination, immutable badges, report links) & Vitest passed |
| 30 | Performance & scalability review + real CPU benchmarks | Completed | `dd026f1` | Vectorized $O(N \log N)$ threshold sweep; 10k cls=146.8ms, 10k 10-cls=125.4ms, 10k reg=9.2ms, 4-fmt report=0.1ms (5 passed) |
| 31 | Security review & hardening regression tests | Completed | `8dca135` | CSP header on HTML reports, regex path redaction in worker, AST audit, tampered `.joblib`, SQLi/traversal, CSV/XSS & 422 guards (4 passed) |
| 32 | ML reliability & statistical boundary audit tests | Completed | `7eb6f1e` | All 20 reliability & anti-leakage invariants verified (`test_ml_evaluation_reliability_audit.py`, 4 passed) |
| 33 | Complete backend & frontend quality gates | Completed | _in this commit_ | Backend: 358 passed, Ruff check/format clean, `pip check` clean; Frontend: 34 files / 60 tests passed, ESLint clean, Vite build 779ms; 0 new deps |
| 34 | End-to-end verification (classification, regression, edge cases, restart) | Completed | _in this commit_ | `test_ml_evaluation_e2e.py` (2 passed: binary cls + opt + cross-run compare + reuse + restart, log1p reg + residuals + 3-class multiclass OvR + separation) |
| 35 | Documentation & Milestone 9 final report | Pending | — | — |

---

## Known Blockers
- None. All Milestone 1–8 components verified on `main` (`8f6d91b`). Zero new mandatory Python or npm dependencies required.

## Important Architecture Decisions
- **ADR-011:** Build `backend/app/ml_engine/evaluation/` as a pure, web/DB/pickle-free unified evaluation package atop existing `training/` and `optimization/` outputs (`compute_classification_metrics`, `compute_regression_metrics`, `METRICS_REGISTRY`, `TrainingArtifactStore`, `SplitManifestStore`). Persist immutable evaluations in SQLite via Alembic migration `0006` (`model_evaluations`), store large bounded diagnostic/prediction JSON payloads in `LocalStorageService("reports")`, and execute heavy evaluations asynchronously via isolated subprocesses (`EvaluationJobManager`).

## Next Implementation Action
- **Step 35:** Create `docs/features/model-evaluation.md`, update all affected documentation (`README.md`, `CHANGELOG.md`, `system-architecture.md`, `api-design.md`, `database-design.md`, `ml-architecture.md`, `security-requirements.md`, `threat-model.md`, `testing-strategy.md`, `milestone-status.md`, `roadmap.md`), commit Step 35, and deliver the 35-section Milestone 9 Final Report.
