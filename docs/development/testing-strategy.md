# Testing Strategy & Quality Gates

Tests must verify meaningful behavior, edge cases, ML reliability, and security boundaries—not inflate coverage numbers.

---

## Testing Layers

| Layer | Tooling | Status | Scope |
| --- | --- | --- | --- |
| Backend unit tests | `pytest` | **Implemented (M1–M8)** | Config validation, storage helpers, CSV/XLSX loader & analyzer, EDA stats, preprocessing transforms/pipelines, experiment & split logic, classification & regression registries, metrics, baselines, CV, runners, ranking, refit, diagnostics, and hyperparameter search spaces/strategies/early stopping/pruning/budgets/profiles. |
| Backend security regression tests | `pytest` | **Implemented (M1.1–M8)** | Path traversal, symlink/overwrite guards, XLSX zip-slip/zip-bomb, CSV NUL bytes, formula-injection export neutralization (EDA & HPO), static AST audits of `ml_engine/` (incl. `optimization/`), cross-task & parameter-overflow rejection, unsafe config import rejection, non-finite JSON 422 sanitization, 500 error redaction, and SHA-256 artifact tamper rejection. |
| Backend API, persistence & E2E tests | `pytest` + `TestClient` | **Implemented (M2–M8)** | All dataset, EDA, preprocessing, experiment, supervised training, and hyperparameter optimization REST endpoints, Alembic migrations `0001`–`0005` upgrade/downgrade, isolated subprocess worker execution, recovery & continuation resume, and full end-to-end workflows with simulated app restarts (**316 backend tests passing**). |
| Backend static & dependency checks | `ruff`, `pip check`, `pip-audit` | **Implemented (CI & local)** | Style, bugbear, bandit security rules (`S`), formatting, dependency integrity, and vulnerability audits. |
| Frontend component & workflow tests | `vitest` + Testing Library | **Implemented (M2–M8, CI)** | Upload/list/detail/preview/quality, EDA charts & workspace, preprocessing workspace, 10-step experiment wizard, classification & regression model selection, live monitor, results dashboards, residual diagnostic charts, unified training history, and hyperparameter optimization setup, Search Space Editor, monitor, SVG charts, results & history (**28 files, 54 tests passing**). |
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
