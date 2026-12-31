# Testing Strategy & Quality Gates

Tests must verify meaningful behavior, edge cases, ML reliability, and security boundaries—not inflate coverage numbers.

---

## Testing Layers

| Layer | Tooling | Status | Scope |
| --- | --- | --- | --- |
| Backend unit tests | `pytest` | **Implemented (M1–M10)** | Config validation, storage helpers, CSV/XLSX loader & analyzer, EDA stats, preprocessing transforms/pipelines, experiment & split logic, classification & regression registries, metrics, baselines, CV, runners, ranking, refit, diagnostics, hyperparameter search spaces/strategies/early stopping/pruning/budgets/profiles, unified evaluation diagnostics & reports, and XAI capability registry, artifact context, data selection, lineage, native/linear/permutation/SHAP/LIME/PDP/ICE/local explanations & insights. |
| Backend security regression tests | `pytest` | **Implemented (M1.1–M10)** | Path traversal, symlink/overwrite guards, XLSX zip-slip/zip-bomb, CSV NUL bytes, formula-injection export neutralization (EDA, HPO, Evaluation & XAI), HTML report XSS escaping & CSP headers, static AST audits of `ml_engine/` (incl. `optimization/`, `evaluation/` & `explainability/`), cross-task & incompatible-endpoint 422 rejection, unsafe config import rejection, non-finite JSON 422 sanitization, 500 error & worker path redaction, and SHA-256 artifact/blob tamper rejection. |
| Backend API, persistence & E2E tests | `pytest` + `TestClient` | **Implemented (M2–M10)** | All dataset, EDA, preprocessing, experiment, supervised training, hyperparameter optimization, model evaluation, and explainable AI REST endpoints, Alembic migrations `0001`–`0007` upgrade/downgrade, isolated subprocess worker execution, recovery & continuation resume, ML reliability audits, CPU benchmarks, and full end-to-end workflows with simulated app restarts (**392 backend tests passing**). |
| Backend static & dependency checks | `ruff`, `pip check`, `pip-audit` | **Implemented (CI & local)** | Style, bugbear, bandit security rules (`S`), formatting, dependency integrity, and vulnerability audits. |
| Frontend component & workflow tests | `vitest` + Testing Library | **Implemented (M2–M10, CI)** | Upload/list/detail/preview/quality, EDA charts & workspace, preprocessing workspace, 10-step experiment wizard, classification & regression model selection, live monitor, results dashboards, residual diagnostic charts, unified training history, hyperparameter optimization setup/monitor/charts/results/history, model evaluation workspaces, and explainable AI workspace & 6 SVG charts (**36 files, 62 tests passing**). |
| Frontend lint & build gate | `eslint`, `vite build`, `npm audit` | **Implemented (CI & local)** | Static analysis, React Hooks safety, production bundle verification, and high-severity npm audit. |
| Full browser E2E tests | Playwright (optional) | **Planned (v1.0)** | Automated headless browser walkthrough across full upload -> train -> evaluate -> predict flow. |

---

## Mandatory Local Gate Commands

```bash
# Backend (from backend/ with .venv activated)
ruff check .
ruff format --check .
pytest -v
pip check

# Frontend (from frontend/)
npm test -- --run
npm run lint
npm run build
```

## Regression Rule

Every confirmed bug fix or security fix must include at least one automated test that fails without the fix and passes with it.
