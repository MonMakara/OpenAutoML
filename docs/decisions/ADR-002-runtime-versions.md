# ADR-002: Supported Runtime Versions (Python & Node.js)

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

Local audit verified Python `3.14.4` and Node.js `v22.22.1` on Ubuntu 26.04.1 LTS. All Milestone 1/1.1 Python dependencies (`fastapi 0.170.4`, `pandas 3.1.2`, `numpy 2.6.0`, `scikit-learn 1.10.0`, `sqlalchemy 2.1.10`, `scipy 1.18.1`, `pytest 9.2.0`) installed from prebuilt wheels and passed `pip check` and all tests on Python 3.14.4. However, Python 3.14 is very new, and teammates, contributors, or future optional ML packages may rely on slightly older LTS Python releases.

## Decision

- **Python:** Target **Python 3.11–3.14**, using **Python 3.12** as the baseline version in GitHub Actions CI (`pyproject.toml` `target-version = "py311"`). Keep code compatible with Python 3.11+ syntax (`from __future__` not required for PEP 604 `X | Y` unions). Do **not** force a local downgrade from 3.14 unless a required dependency breaks compatibility.
- **Node.js:** Target **Node.js 22 LTS** (minimum Node.js 18+) for the React + Vite frontend and CI.

## Alternatives Considered

1. **Require Python 3.14 strictly:** Rejected—excludes Ubuntu 24.04 LTS / macOS / Windows contributors running Python 3.11–3.13.
2. **Force immediate downgrade of local environment to Python 3.12:** Rejected—unnecessary disruption since all current packages work cleanly on Python 3.14.4.

## Consequences

- **Positive:** Broad contributor compatibility and predictable CI builds while working smoothly on the current Ubuntu 26.04 workstation.
- **Negative:** Developers using Python 3.14 should avoid 3.14-only stdlib features (guarded by Ruff's `target-version = "py311"`).
