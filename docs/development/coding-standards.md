# Coding & UX Standards

## Backend (Python / FastAPI)

- Follow PEP 8, formatted and linted with **Ruff** (`backend/pyproject.toml`).
- Add type hints on public functions, Pydantic schemas, and configuration classes.
- Keep functions small, focused, and independently testable.
- Never hardcode paths, limits, or secrets; use `app.core.config.get_settings()`.
- Raise explicit domain exceptions (`app/ml_engine/exceptions.py`, `app/core/storage.py`) rather than catching broad `Exception` silently.
- Use `logging.getLogger(__name__)` for operational events; never log raw user dataset contents or secrets.
- Keep `app/ml_engine/` completely free of FastAPI/Starlette imports.

## Frontend (React / Vite / CSS)

- Lint all JS/JSX with **ESLint** (`frontend/eslint.config.js`).
- Keep UI components small and focused; move network requests into `frontend/src/services/`.
- Explicitly handle **loading**, **empty**, **success**, and **error** states.
- Cancel in-flight requests cleanly on unmount via `AbortController`.
- Follow **WCAG 2.2 AA** fundamentals: semantic landmarks (`main`, `header`, `section`), labeled inputs, keyboard-accessible buttons/forms, readable contrast, and `role="status"` / `role="alert"` for dynamic state updates.
- Never render untrusted dataset strings with `dangerouslySetInnerHTML`.

## General Rules

- Do not add unused dependencies or speculative abstractions.
- Do not suppress linter, compiler, or test warnings just to turn checks green.
- Write comments to explain *why* a non-obvious decision or guard exists, not *what* obvious syntax does.
