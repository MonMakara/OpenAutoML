# backend/AGENTS.md — Backend & ML Engine Rules

Extends root `AGENTS.md`. Do not contradict root governance rules.

## Layer Boundaries

- `app/api/`: HTTP routing, request parsing, status codes, and delegating to services. No complex ML or data-processing logic here.
- `app/schemas/`: Shared Pydantic v2 request/response models. Coordinate before changing existing fields.
- `app/services/`: Application workflows coordinating storage, database, and `ml_engine`.
- `app/ml_engine/`: Pure Python/pandas/scikit-learn data and ML modules. **Must never import `fastapi` or `starlette`.**
- `app/core/`: Environment-driven configuration (`config.py`), logging (`logging.py`), storage abstraction (`storage.py`), and future database setup.

## Coding & Security Rules

- Use Python type hints on public functions and PEP 8 formatting enforced by Ruff (`pyproject.toml`).
- Read settings through `app.core.config.get_settings()` rather than hardcoding paths, limits, or origins.
- Use `app.core.storage.LocalStorageService` for filesystem access; never construct paths directly from user filenames.
- Raise explicit domain exceptions (`app/ml_engine/exceptions.py`) rather than catching broad `Exception` silently.
- Ensure all values returned toward JSON APIs handle `NaN`, `NaT`, `pd.NA`, `inf`, and `-inf` safely.
- When implementing ML features in future milestones, follow `docs/architecture/ml-architecture.md` (fit preprocessing strictly on training splits; prevent leakage).

## Verification Commands

Run from `backend/` with `backend/.venv` activated:

```bash
ruff check .
ruff format --check .
pytest -v
pip check
```

Update `backend/requirements.txt` for runtime dependencies only; put test/lint/audit tools in `backend/requirements-dev.txt`.
