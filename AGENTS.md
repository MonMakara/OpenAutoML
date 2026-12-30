# AGENTS.md — Authoritative AI-Agent Instructions for OpenAutoML

This document is the authoritative operating manual for every AI coding agent working in **OpenAutoML**. Scoped files (`backend/AGENTS.md`, `frontend/AGENTS.md`) extend these rules for their respective directories and must never contradict this file.

---

## 1. Project Purpose & Current Architecture

**OpenAutoML** is an open-source Automated Machine Learning (AutoML) web platform for tabular datasets (CSV and XLSX), built for beginners, students, analysts, and developers.

- **Architecture:** Modular monolith with clear layer boundaries (`frontend` -> `api` -> `schemas` -> `services` -> `ml_engine` / `core`). See `docs/architecture/system-architecture.md`.
- **Technology stack:** Python, FastAPI, Uvicorn, pandas, NumPy, openpyxl, scikit-learn, joblib, SQLAlchemy, SQLite, pytest, Ruff (backend); React, Vite, JavaScript, modern CSS, ESLint (frontend).
- **Current verified status:** Always check `docs/project/milestone-status.md` before assuming any feature exists. Do not invent or document unimplemented features.

## 2. Repository Structure

```text
OpenAutoML/
├── AGENTS.md                 # Root AI governance rules (this file)
├── backend/                  # FastAPI API, config, storage, ML engine, tests
│   └── AGENTS.md             # Backend-specific rules
├── frontend/                 # React + Vite web application
│   └── AGENTS.md             # Frontend-specific rules
├── storage/                  # Local runtime files (contents ignored by Git)
├── docs/                     # Architecture, security, development, project, ADRs
├── .github/                  # Issue templates, PR template, CI workflows
├── .env.example              # Safe environment variable placeholders
└── README.md                 # Setup and usage entry point
```

## 3. Feature-Based Ownership & Shared Interfaces

OpenAutoML uses **feature-based full-stack ownership**. Both human developers may work across backend, ML engine, database, frontend, tests, and docs.

- Every task must correspond to a tracked **GitHub Issue** with one assigned human owner and a clear scope.
- **Never** start unassigned work or expand a task into unrelated features without human approval.
- **Critical shared components requiring explicit coordination before editing:**
  - `backend/app/core/config.py`, `backend/app/core/storage.py`, `.env.example`
  - Database schemas and migrations (once added)
  - Shared Pydantic schemas (`backend/app/schemas/`) and REST API contracts
  - ML engine public interfaces (`backend/app/ml_engine/__init__.py`)
  - Dependency manifests and lockfiles (`requirements*.txt`, `package.json`, `package-lock.json`)
  - CI workflows (`.github/workflows/`)
  - Shared frontend navigation, API client (`frontend/src/services/api.js`), and global CSS (`frontend/src/index.css`)
  - `AGENTS.md` files and architecture documents
- If your task touches a shared component that may overlap another active task, **stop and flag the conflict risk** to the developer before editing.

## 4. Mandatory Task Lifecycle

Follow these 9 steps on every task:

1. **Read Context:** Read root `AGENTS.md`, relevant scoped `AGENTS.md`, `README.md`, applicable `docs/`, the task issue, and existing code/tests.
2. **Check Workspace:** Run `git status`, inspect current branch, local modifications, and recent history. Never assume knowledge of another developer's unpublished local work.
3. **Analyze:** Identify affected files, compatibility requirements, security risks, conflict risks, and required tests.
4. **Plan:** Present a concise implementation plan. Pause for human approval before breaking architecture changes, destructive actions, security-sensitive design changes, data-loss migrations, unclear ownership, or shared-component conflicts.
5. **Implement:** Make the smallest complete change satisfying the acceptance criteria. Avoid unrelated refactoring.
6. **Validate:** Run all relevant tests, linters, builds, and security checks. Distinguish pre-existing failures from newly introduced ones. Never fabricate results.
7. **Review:** Inspect the full diff for correctness, security, maintainability, backward compatibility, unused dependencies, and sensitive data.
8. **Document:** Update directly affected docs only. Record task-specific notes in the issue/PR rather than editing shared status files concurrently.
9. **Report:** Deliver the required final task report (Section 10).

## 5. Git & Branching Rules

- Branch naming: `feature/<id>-<slug>`, `fix/<id>-<slug>`, `refactor/<id>-<slug>`, `docs/<id>-<slug>`, `chore/<id>-<slug>`, `security/<id>-<slug>`.
- Conventional commit format: `type(scope): concise summary` (e.g., `feat(dataset): add upload endpoint`).
- **Never** develop directly on `main`, force-push shared branches, overwrite/reset unrecognized developer work, merge PRs without review, or push/change remote settings without explicit human authorization.
- **Never** commit `.venv/`, `node_modules/`, `.env`, secrets, user datasets, generated models, runtime SQLite DBs, or build artifacts.
- Never silently resolve semantic merge conflicts by guessing; escalate to the human owner.

## 6. Security Requirements

- Treat all uploaded datasets and user inputs as **untrusted input**.
- Never trust file extensions or MIME types alone; validate file structure, size limits, row/column bounds, and archive decompression limits.
- Never use user-controlled filenames in filesystem paths; use random storage IDs and canonical containment checks.
- Never deserialize untrusted `pickle` or `joblib` files.
- Never hardcode secrets, credentials, or personal paths; load configuration via environment variables with safe defaults.
- Never expose stack traces or internal paths in API error responses.
- See `SECURITY.md` and `docs/security/threat-model.md`.

## 7. Coding, Testing & Documentation Standards

- Follow `docs/development/coding-standards.md` and `docs/development/testing-strategy.md`.
- Keep modules focused and independently testable:
  - API routes must not contain complex ML or business logic.
  - `ml_engine/` must never import FastAPI.
  - Frontend UI components must call backend APIs exclusively through `frontend/src/services/`.
- Do not add unused dependencies, suppress warnings/errors just to pass checks, or disable security checks/tests.
- Every bug fix or security fix requires a regression test.
- Keep documentation strictly aligned with implemented reality.

## 8. Definition of Done

A task is **ready for human review** (never self-marked as "reviewed" or "merged") only when:

- All acceptance criteria are met and existing functionality remains intact.
- Relevant tests, linting, and build checks have been **executed and passed** (or blockers honestly reported).
- Security impact and API compatibility have been reviewed; no secrets or runtime artifacts are staged.
- Documentation is updated where required and the full diff has been reviewed.
- See `docs/development/definition-of-done.md`.

## 9. Prohibited Actions

- Do not rewrite the project or replace the tech stack without explicit approval.
- Do not delete working features or begin future milestones outside the assigned task.
- Do not introduce paid cloud dependencies or speculative infrastructure (Redis, Celery, Kubernetes, etc.).
- Do not install system-level software or modify files outside the workspace without approval.
- Do not claim tests, linters, builds, or GitHub protections passed/exist unless verified.

## 10. Required Final Task Report

Every completed task report must include:

1. Task completed & summary
2. Files changed (created, modified, moved, deleted)
3. Commands executed and actual validation results
4. Security considerations
5. Architecture decisions (if any)
6. Known limitations / remaining work
7. Potential integration conflicts
8. Suggested conventional commit message
