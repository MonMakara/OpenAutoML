# ADR-010: Automated Hyperparameter Optimization Architecture (`AML-080`)

- **Status:** Accepted
- **Date:** 2026-12-30
- **Task:** Milestone 8 (`AML-080`)

---

## Context

OpenAutoML already provides a unified, task-aware supervised training engine (`backend/app/ml_engine/training/`) covering 11 core + 3 optional classifiers and 14 core + 3 optional regressors, leakage-safe Milestone 4 preprocessing (`TabularPreprocessor`), reproducible `SplitManifestStore`, shared cross-validation (`cross_validation.py`), direction-aware comparison and development-only refit (`comparison.py`), isolated subprocess execution (`training_executor.py`), and SHA-256-verified internal model artifacts (`TrainingArtifactStore`).

Milestone 8 adds automated hyperparameter tuning (Grid Search, Random Search, and optional Optuna Bayesian/TPE optimization) across both classification and regression without duplicating the existing training infrastructure or leaking held-out test data.

---

## Decisions

1. **Layered Optimization Package (`backend/app/ml_engine/optimization/`):**
   - Pure Python/NumPy/pandas/scikit-learn modules strictly prohibited from importing `fastapi`, `starlette`, `sqlalchemy`, `alembic`, `pickle`, `joblib`, or `subprocess`.
   - Reuses `DEFAULT_MODEL_REGISTRY`, `validate_candidate_config()`, `create_estimator()`, `materialize_cv_folds()`, `fit_and_evaluate_partition()`, `fit_and_evaluate_regression_partition()`, `compute_regression_diagnostics()`, and `refit_selected_candidate()` directly—never duplicating estimator instantiation, preprocessing, or metric calculation.
2. **Authoritative Search Space Registry:**
   - Search spaces derive strictly from `DEFAULT_MODEL_REGISTRY` allowlisted hyperparameters (never `eval` or arbitrary expressions) with explicit declarative conditional compatibility rules (e.g., `svc` kernel/gamma/degree, `logistic_regression` solver/penalty/l1_ratio, `svr` kernel/gamma).
   - Optional models (`xgboost`, `lightgbm`, `catboost`) expose search spaces only when `spec.is_available()` is true.
3. **Optional Optuna Integration & Single Source of State:**
   - Optuna remains strictly optional (checked via `importlib.util.find_spec("optuna")`). Core `grid_search` and `random_search` operate with zero new dependencies.
   - OpenAutoML's SQLite database (`optimization_runs`, `optimization_trials`) is the sole authoritative state store—Optuna runs in-memory inside the isolated worker without maintaining a competing Optuna RDB storage that could diverge or deadlock SQLite.
   - Resuming an interrupted/cancelled optimization run continues remaining trials cleanly and explicitly records continuation semantics (`resumed_from_trial_count`, noting adaptive sampler state is re-seeded from completed trials or fresh rather than claiming bit-for-bit identical search trajectory).
4. **Dedicated Persistence Tables (Migration `0005`):**
   - Add `optimization_runs`, `optimization_trials`, and `optimization_artifacts` via Alembic migration `0005_create_optimization_tables`, preserving Migration `0004` (`training_runs`, `training_candidates`, `training_artifacts`) untouched for 100% backward compatibility.
   - Individual trials persist compact JSON metrics, parameters, and fold summaries without saving large fitted `.joblib` binaries per trial; binaries are created only on explicit development-only refit via `TrainingArtifactStore`.
5. **Leakage & Selection-Bias Governance:**
   - Held-out `test_indices` never participate in search, early stopping, pruning, or trial ranking.
   - Estimator early stopping uses inner training-only validation splits strictly inside each training fold and is automatically disabled when group or chronological split constraints make random inner splits leakage-prone.
   - All results and UIs explicitly note that best hyperparameter search CV scores can be optimistically biased due to multiple-configuration selection and are not unbiased estimates of final held-out generalization (Milestone 9).

---

## Consequences

- Zero new mandatory Python or JavaScript dependencies.
- 100% preservation of Milestones 1–7 classification and regression training workflows.
- Clean preparation for Milestone 9 (held-out final test evaluation & explainability) via `optimization_artifacts` linked to `split_id`, `dataset_checksum`, and untouched `held_out_test_row_count`.
