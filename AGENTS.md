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

## 4. Mandatory Step-Based Task Lifecycle

### Before Starting a Task

1. **Read Context:** Read root `AGENTS.md`, relevant scoped `AGENTS.md`, `README.md`, applicable `docs/`, the task issue, and existing code/tests.
2. **Check Workspace:** Run `git status` and `git branch`, inspect the active branch, local modifications, and recent history. Never assume knowledge of another developer's unpublished local work.
3. **Analyze & Decompose:** Understand the acceptance criteria, divide the task into small, meaningful implementation steps, and identify dependencies, security risks, compatibility requirements, and shared interfaces.
4. **Plan:** Present a concise step-by-step plan. Pause for human approval before breaking architecture changes, destructive actions, security-sensitive design changes, data-loss migrations, unclear ownership, or shared-component conflicts.

### For Every Implementation Step (Mandatory Per-Step Commit Loop)

Every completed implementation step that produces repository changes **must result in exactly one logical Git commit** on the assigned development branch. Do **not** wait until the entire task or milestone finishes before committing, and do **not** create commits for read-only investigation, planning, or steps with no repository changes.

For each implementation step:

1. **Implement** the smallest complete change for the step (avoid unrelated refactoring).
2. **Inspect** the modified files and review the diff.
3. **Validate** by running relevant tests, linters, builds, and security checks. Distinguish pre-existing failures from newly introduced ones; never fabricate results.
4. **Fix** any issues introduced by the step. Never commit knowingly broken code simply to satisfy the commit rule; if blocked, stop and report the blocker.
5. **Review the Git diff** (`git diff`) for correctness, security, maintainability, backward compatibility, unused dependencies, and sensitive data.
6. **Stage only files belonging to the completed step** explicitly by path (avoid blind `git add .`) and inspect `git diff --cached`. Include the active milestone progress record update (`docs/project/milestones/M<N>_PROGRESS.md`) in the same commit rather than creating separate progress-only commits.
7. **Create one meaningful Git commit** following Conventional Commits.
8. **Verify** the commit was created cleanly (`git log -1` and `git status`).
9. **Proceed** to the next implementation step only after the current step is validated and committed.

### Session Recovery Procedure (Interrupted Tasks)

If a development session is interrupted (e.g., quota or restart), the resuming AI agent must:

1. Read root `AGENTS.md` and applicable scoped `AGENTS.md` files.
2. Read the active milestone progress record under `docs/project/milestones/` (e.g., `M6_PROGRESS.md`).
3. Inspect `git status`, `git branch`, and recent `git log`.
4. Inspect any unfinished staged or unstaged changes without discarding or resetting developer/agent work.
5. Verify the last completed step and resume from the first incomplete step (never restart completed work).

### After All Steps Complete

- Update directly affected documentation only (do not concurrently edit shared task-status files).
- Deliver the required Final Task Report (Section 10) including the per-step commit summary.

## 5. Git, Branching & Step-Based Commit Policy

### Branching
- Branch naming: `feature/<id>-<slug>`, `fix/<id>-<slug>`, `refactor/<id>-<slug>`, `docs/<id>-<slug>`, `chore/<id>-<slug>`, `security/<id>-<slug>`.
- Commit **only** to the assigned development branch. **Never** develop or commit directly on `main`.

### Commit Message Standard (Conventional Commits)
- Format: `<type>(<scope>): <description>`
- Allowed types: `feat`, `fix`, `refactor`, `test`, `docs`, `style`, `perf`, `security`, `build`, `ci`, `chore`.
- Include the relevant task ID (e.g., `Task: AML-010`) in the commit body when available.

### Commit Granularity
- Each commit must represent one meaningful, coherent change that leaves the repository in a consistent, reviewable state.
- Where practical, include implementation and its corresponding tests in the same commit.
- Do **not** bundle an entire milestone into one giant commit, create noisy commits for every single file, create empty commits, or split mutually dependent changes in a way that breaks the build or tests.

### Automatic Local Commit Authorization
- AI agents are **authorized to automatically create local Git commits** for successfully validated implementation steps on their assigned development branches without repeatedly asking permission.
- This authorization **never** includes: pushing to remote repositories, merging branches, force-pushing, rewriting Git history, amending existing commits, creating releases, or modifying remote repository settings. Those require explicit human authorization.

### Git Safety Rules
- Never commit unrelated changes, another developer's unfinished changes, secrets, private data, `.venv/`, `node_modules/`, `.env`, runtime SQLite DBs, generated user datasets, trained models, or build artifacts.
- Avoid blindly using `git add .`; always inspect staged changes before committing.
- If unrelated staged or unstaged changes already exist, preserve them untouched and exclude them from your commits.
- Never amend existing commits, rewrite Git history, run destructive Git commands, or bypass required Git hooks/security checks without authorization.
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
- Each completed implementation step was validated and committed as one logical Conventional Commit on the assigned development branch.
- Relevant tests, linting, and build checks have been **executed and passed** (or blockers honestly reported).
- Security impact and API compatibility have been reviewed; no secrets or runtime artifacts are staged or committed.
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
2. Per-step commit summary (using actual commit hashes and validation results—never fabricated):
   - Step number
   - Completed work
   - Commit hash
   - Commit message
   - Validation results
   - Remaining issues
3. Files changed (created, modified, moved, deleted)
4. Commands executed and actual validation results
5. Security considerations
6. Architecture decisions (if any)
7. Known limitations / remaining work
8. Potential integration conflicts
