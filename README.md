# OpenAutoML

OpenAutoML is an open-source Automated Machine Learning (AutoML) web platform for tabular datasets (CSV and Excel). Its goal is to make machine learning accessible to beginners, students, developers, and data analysts without requiring them to write training code manually.

> **Current Status (Milestone 1.1 — Hardened Foundation & Collaborative Setup):**  
> The repository currently provides a hardened modular foundation: FastAPI backend with environment-driven configuration, structured logging, safe local storage gateway, hardened CSV/XLSX dataset loader and analyzer, React + Vite frontend with health check, AI-agent governance (`AGENTS.md`), GitHub collaboration templates, automated quality/security gates (Ruff, ESLint, pytest, CI), and architecture/security documentation.  
> Dataset upload endpoints, SQLite persistence, model training, evaluation, and predictions begin in Milestone 2. See [docs/project/milestone-status.md](docs/project/milestone-status.md).

> **Deployment Notice:** OpenAutoML is currently for **local, single-user development only**. Do not expose it to the public internet without authentication, authorization, and TLS. See [SECURITY.md](SECURITY.md).

---

## Currently Implemented Capabilities

- **Backend foundation (`backend/`):**
  - FastAPI app factory with environment-driven `Settings` (`backend/app/core/config.py`), `.env.example`, structured logging, safer CORS defaults, and generic HTTP 500 error redaction.
  - Health endpoints (`GET /`, `GET /api/health`) and automatic Swagger UI (`/docs`).
  - Containment-enforced `LocalStorageService` (`backend/app/core/storage.py`) using UUID4 storage keys and display filename sanitization.
  - Hardened CSV/XLSX dataset loader (`backend/app/ml_engine/dataset_loader.py`) with extension/size/row/column limits, CSV NUL-byte sniffing, XLSX zip-slip and zip-bomb checks, duplicate/blank column normalization, and strict JSON preview generation.
  - Basic dataset analyzer (`backend/app/ml_engine/dataset_analyzer.py`) detecting numerical vs. categorical columns, missing values, duplicates, unique counts, and finite numerical summary statistics.
- **Frontend foundation (`frontend/`):**
  - React 19 + Vite scaffold with centralized `apiRequest()` client (`AbortController` timeout/cancellation), accessible `StatusBadge`, and live backend health status dashboard.
- **Quality, security & collaboration setup:**
  - Root and scoped AI-agent manuals (`AGENTS.md`, `backend/AGENTS.md`, `frontend/AGENTS.md`).
  - GitHub issue templates, PR template, and CI workflow (`.github/workflows/ci.yml`).
  - Backend linting/formatting (`ruff`), testing (`pytest`), dependency checks (`pip check`, `pip-audit`).
  - Frontend linting (`eslint`), production build (`vite build`), and audit (`npm audit`).

---

## Technology Stack

- **Backend:** Python (3.11–3.14; CI baseline 3.12), FastAPI, Uvicorn, pandas, NumPy, openpyxl, scikit-learn, joblib, SQLAlchemy, SQLite, pytest, Ruff, pip-audit
- **Frontend:** React, Vite, JavaScript, Modern CSS, ESLint (Node.js 22 LTS recommended)

---

## Project Folder Structure

```text
OpenAutoML/
├── AGENTS.md                 # Authoritative AI-agent instructions
├── CONTRIBUTING.md           # Branching, commits, PR & GitHub rules
├── SECURITY.md               # Security policy and implemented vs. planned controls
├── CHANGELOG.md              # Milestone change history
├── CODE_OF_CONDUCT.md
├── LICENSE                   # MIT License
├── .env.example              # Safe environment variable placeholders
├── .github/
│   ├── ISSUE_TEMPLATE/       # Development task, feature request, bug report
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── workflows/ci.yml      # Backend + frontend CI checks
├── backend/
│   ├── AGENTS.md             # Backend-scoped AI instructions
│   ├── app/
│   │   ├── api/              # Thin FastAPI route handlers
│   │   ├── core/             # config.py, logging.py, storage.py
│   │   ├── ml_engine/        # Web-agnostic dataset loader, analyzer, future ML
│   │   ├── schemas/          # Shared Pydantic v2 contracts
│   │   ├── services/         # Application services (Milestone 2+)
│   │   ├── utils/            # Shared helpers
│   │   └── main.py           # FastAPI app factory & entry point
│   ├── tests/                # Unit, API, config, storage & security regression tests
│   ├── pyproject.toml        # Ruff lint & format config
│   ├── pytest.ini            # Pytest config
│   ├── requirements.txt      # Runtime dependencies
│   └── requirements-dev.txt  # Dev/test/lint/audit dependencies
├── frontend/
│   ├── AGENTS.md             # Frontend-scoped AI instructions
│   ├── src/
│   │   ├── components/       # Reusable UI components
│   │   ├── pages/            # Page views
│   │   ├── services/         # Centralized API client (api.js)
│   │   ├── App.jsx / App.css / index.css / main.jsx
│   ├── eslint.config.js      # ESLint flat config
│   ├── package.json
│   └── vite.config.js        # Vite config with `/api` proxy to port 8000
├── storage/                  # Local runtime files (contents ignored by Git)
│   ├── datasets/
│   ├── models/
│   ├── reports/
│   └── temporary/
├── docs/
│   ├── architecture/         # System, API, database, and ML standards
│   ├── development/          # Team workflow, coding, testing, Definition of Done
│   ├── project/              # Requirements, roadmap, verified milestone status
│   ├── security/             # Threat model and security requirements
│   └── decisions/            # Architecture Decision Records (ADRs)
└── examples/                 # Future example datasets
```

---

## Prerequisites (Linux / Ubuntu)

- **Python 3.11–3.14** with `venv` and `pip`
- **Node.js 18+ (22 LTS recommended)** and **npm**
- **Git**

```bash
# Ubuntu setup if missing
sudo apt update && sudo apt install -y python3-venv python3-pip nodejs npm git
```

---

## Installation & Environment Setup

### 1. Clone and Configure Environment (Optional)

```bash
git clone <repository-url>
cd OpenAutoML

# Optional: create a local .env override from safe placeholders (never commit .env)
cp .env.example .env
```

### 2. Backend Setup

```bash
# Create an isolated virtual environment inside backend/
python3 -m venv backend/.venv

# Activate the virtual environment
source backend/.venv/bin/activate

# Install runtime + dev/lint/test dependencies
pip install -r backend/requirements-dev.txt
```

### 3. Frontend Setup

```bash
cd frontend
npm install
```

---

## Running the Application

Start the backend and frontend in separate terminals.

### Backend (FastAPI)

```bash
source backend/.venv/bin/activate
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- Root: `http://127.0.0.1:8000/`
- Health: `http://127.0.0.1:8000/api/health`
- Swagger UI: `http://127.0.0.1:8000/docs`

### Frontend (React + Vite)

```bash
cd frontend
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` requests to `http://127.0.0.1:8000`.

---

## Running Tests & Quality Checks

### Backend

```bash
source backend/.venv/bin/activate
cd backend
ruff check .
ruff format --check .
pytest -v
pip check
```

### Frontend

```bash
cd frontend
npm run lint
npm run build
```

---

## Troubleshooting

- **`ModuleNotFoundError: No module named 'app'`**: Make sure you run `uvicorn` and `pytest` from inside the `backend/` directory with `backend/.venv` activated.
- **Frontend shows "Backend offline"**: Confirm `uvicorn` is running on `127.0.0.1:8000` and check `OPENAUTOML_CORS_ORIGINS` if running Vite on a different port.
- **Startup fails with `OPENAUTOML_DEBUG` error**: Debug mode is intentionally blocked when `OPENAUTOML_ENV=production`. Set `OPENAUTOML_DEBUG=false`.

---

## Documentation Index

- **AI-Agent Governance:** [AGENTS.md](AGENTS.md), [backend/AGENTS.md](backend/AGENTS.md), [frontend/AGENTS.md](frontend/AGENTS.md)
- **Architecture:** [System](docs/architecture/system-architecture.md) · [API](docs/architecture/api-design.md) · [Database](docs/architecture/database-design.md) · [ML Standards](docs/architecture/ml-architecture.md)
- **Development:** [Team Workflow](docs/development/team-workflow.md) · [Coding Standards](docs/development/coding-standards.md) · [Testing Strategy](docs/development/testing-strategy.md) · [Definition of Done](docs/development/definition-of-done.md)
- **Security:** [Security Policy](SECURITY.md) · [Threat Model](docs/security/threat-model.md) · [Security Requirements](docs/security/security-requirements.md)
- **Project:** [Requirements](docs/project/requirements.md) · [Roadmap](docs/project/roadmap.md) · [Verified Status](docs/project/milestone-status.md)
- **Decisions:** [ADR-001](docs/decisions/ADR-001-modular-monolith.md) · [ADR-002](docs/decisions/ADR-002-runtime-versions.md) · [ADR-003](docs/decisions/ADR-003-storage-and-database-boundaries.md) · [ADR-004](docs/decisions/ADR-004-feature-based-collaboration.md)

---

## Contributing & License

See [CONTRIBUTING.md](CONTRIBUTING.md) for feature-based workflow, branching, and PR guidelines. Licensed under the [MIT License](LICENSE).
