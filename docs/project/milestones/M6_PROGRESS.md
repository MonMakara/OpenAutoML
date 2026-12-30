# Milestone 6 Progress Tracker (`AML-060`)

- **Milestone ID:** M6
- **Task ID:** AML-060 — Classification Training Engine
- **Current Branch:** `feature/aml-060-classification-training`
- **Base Commit:** `3308e86` (`feature/aml-050-ml-problem-configuration`, 197 backend tests + 34 frontend tests verified)
- **Status Legend:** `Pending` | `In Progress` | `Completed` | `Blocked`

---

## Implementation Steps

| Step | Title | Status | Commit | Validation Summary |
| --- | --- | --- | --- | --- |
| 0 | Persistent milestone recovery tracking | Completed | `70a687e` | Governance docs updated (`AGENTS.md`, `team-workflow.md`, `M6_PROGRESS.md`) |
| 1 | Classification architecture audit & shared training architecture | Completed | `6bca6d7` | ADR-008 + `training/` core & exceptions; Ruff + pytest verified |
| 2 | Classification algorithm registry (11 core + 3 optional) | Completed | `93f1178` | `registry.py`, `classification/models.py`, registry tests passed |
| 3 | Model configuration & validation schemas | Completed | `fd43066` | `configuration.py` + validation tests passed |
| 4 | Safe estimator factory | Completed | `10d3a5e` | `classification/factory.py` fits all 11 core classifiers |
| 5 | Leakage-safe classification training pipelines | Completed | `f0f10e2` | `classification/pipeline.py` + leakage & sparse/dense tests passed |
| 6 | Binary & multiclass target label management | Completed | `355f1d3` | `classification/labels.py` + label/alignment tests passed |
| 7 | Training-only class imbalance handling | Completed | `3a88940` | `imbalance.py` (oversampling, undersampling, SMOTE + strict guards) passed |
| 8 | Classification metric calculation engine | Completed | `7110d26` | `classification/metrics.py` + hand-verified metric tests passed |
| 9 | Baseline classification models (`DummyClassifier`) | Completed | `c26d748` | `classification/baseline.py` + imbalanced majority floor tests passed |
| 10 | Classification trainer | Completed | `a2851a3` | `classification/trainer.py` (binary, multiclass, failure capture) passed |
| 11 | Cross-validation execution | Completed | `0857577` | `cross_validation.py` (shared folds, zero test leakage, group CV) passed |
| 12 | Multi-model training & transparent profiles | Completed | `959ce1f` | `runner.py` (Fast/Balanced/Thorough/Custom, baseline, cancel) passed |
| 13 | Candidate comparison & final refit | Completed | `92927d5` | `comparison.py` (direction-aware ranking + dev-only refit) passed |
| 14 | Training run persistence (SQLAlchemy + Alembic `0004`) | Completed | `a307f53` | `models/training.py`, migration `0004`, `training_repository.py` passed |
| 15 | Bounded background execution & cancellation/recovery | Completed | `6f2c632` | `training_worker.py`, `training_executor.py`, subprocess + recovery tests passed |
| 16 | Trusted internal classification artifact management | Completed | `ab930b6` | `training_artifact_store.py` (SHA-256 verify, tamper block, reload) passed |
| 17 | Classification training REST API (10 endpoints) | Completed | `2eeba0b` | `schemas/training.py`, `training_service.py`, `api/training.py` + API tests passed |
| 18 | Frontend classification model selection UI | Completed | `ce1a827` | `trainingApi.js`, `ModelSelectionPage.jsx`, Vitest/ESLint/build passed |
| 19 | Frontend training monitoring dashboard | Completed | `0e85bf0` | `TrainingRunMonitorPage.jsx` + polling/cancel tests passed |
| 20 | Frontend classification results workspace | Completed | `bee641e` | `ClassificationResultsPanel.jsx` (table, charts, fold details, refit) passed |
| 21 | Frontend training run history | Completed | `3b14955` | `TrainingHistoryPage.jsx` + split compatibility warning tests passed |
| 22 | Performance & resource management audit + benchmarks | Completed | `71ab9d6` | Baseline fast-path optimization + 500/2000-row CPU benchmarks verified |
| 23 | Security audit & regression tests | Completed | `2b1cac4` | Worker path redaction + AST/API/artifact security tests passed |
| 24 | ML reliability & leakage prevention audit | Completed | `8d01a09` | Distribution-shift, SMOTE-in-fold, temporal, SVC honesty, artifact repro passed |
| 25 | Complete backend & frontend quality gates | Completed | `a806869` | 237 pytest, 38 Vitest, Ruff, ESLint, Vite build, `pip check`, zero new deps |
| 26 | End-to-end verification (binary, multiclass, imbalanced, cancel, restart) | Completed | `a806869` | `test_ml_classification_e2e.py` (binary imbalanced + restart + multiclass) passed |
| 27 | Documentation & Milestone 6 final report | Completed | _in this commit_ | `classification-training.md`, `README.md`, `CHANGELOG.md`, architecture/security/status docs updated |

---

## Known Blockers
- None. Note: Optional third-party libraries (`xgboost`, `lightgbm`, `catboost`, `imbalanced-learn`) are not installed in Python 3.14.4 `backend/.venv`; core scikit-learn 1.10.0 stack and pure-NumPy/scikit-learn training-only resampling are fully available, and optional models/SMOTENC degrade gracefully with clear availability metadata.

## Important Architecture Decisions
- `ADR-008` (to be recorded in Step 1): Reusable `backend/app/ml_engine/training/` core + `classification/` specialization, isolated subprocess worker for background training execution, and integrity-checked internal pipeline artifacts under `LocalStorageService("models")`.

## Next Implementation Action
- **Complete:** Milestone 6 (`AML-060`) is verified locally and ready for human review on branch `feature/aml-060-classification-training`. Awaiting developer authorization before any push or merge.
