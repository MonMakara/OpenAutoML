# Testing Strategy & Quality Gates

Tests must verify meaningful behavior, edge cases, and security boundaries—not inflate coverage numbers.

---

## Testing Layers

| Layer | Tooling | Status | Scope |
| --- | --- | --- | --- |
| Backend unit tests | `pytest` | **Implemented** | Config validation, storage helpers, dataset loader, dataset analyzer. |
| Backend security regression tests | `pytest` | **Implemented** | Path traversal, XLSX zip-slip/zip-bomb, CSV NUL bytes, row/col limits, non-finite JSON, 500 error redaction. |
| Backend API integration tests | `pytest` + `TestClient` | **Implemented (health); Expanding in M2+** | HTTP status codes, Pydantic schemas, end-to-end request flows. |
| Backend static & dependency checks | `ruff`, `pip check`, `pip-audit` | **Implemented** | Style, bugbear, bandit security rules (`S`), formatting, dependency vulnerabilities. |
| Frontend lint & build gate | `eslint`, `vite build`, `npm audit` | **Implemented** | Static analysis, React Hooks safety, production bundle check, high-severity npm audit. |
| Frontend component tests | `vitest` + Testing Library | **Planned (M2+)** | Add once interactive upload/preview/experiment forms are built. |
| End-to-end workflow tests | Playwright (optional) | **Planned (v1.0)** | Full upload -> train -> compare -> predict flow. |

---

## Mandatory Local Gate Commands

```bash
# Backend (from backend/ with .venv activated)
ruff check .
ruff format --check .
pytest -v
pip check

# Frontend (from frontend/)
npm run lint
npm run build
```

## Regression Rule

Every confirmed bug fix or security fix must include at least one automated test that fails without the fix and passes with it.
