# Contributing to OpenAutoML

Thank you for contributing to OpenAutoML! Both human developers and AI-assisted workflows follow the same engineering standards.

## Before You Start

1. Read [README.md](README.md), [AGENTS.md](AGENTS.md), and [docs/development/team-workflow.md](docs/development/team-workflow.md).
2. Confirm there is a **GitHub Issue** for your task with a single assigned owner.
3. Check if your task modifies any shared component listed in [AGENTS.md](AGENTS.md) and coordinate with your teammate first.

## Branching & Commit Conventions

- Never commit directly to `main`.
- Create a dedicated branch per issue:
  - `feature/<id>-<slug>`
  - `fix/<id>-<slug>`
  - `security/<id>-<slug>`
  - `refactor/<id>-<slug>`
  - `docs/<id>-<slug>`
  - `chore/<id>-<slug>`
- Use [Conventional Commits](https://www.conventionalcommits.org/):
  - `feat(dataset): implement validated dataset upload`
  - `fix(ml): handle all-null numerical columns`
  - `security(upload): block xlsx zip-bomb expansion`
  - `test(api): add upload validation regression tests`
  - `docs(project): update milestone status`
  - `chore(ci): configure backend and frontend checks`

## Local Verification Before Opening a Pull Request

Run all applicable quality gates locally:

```bash
# Backend checks (from backend/ with .venv active)
ruff check .
ruff format --check .
pytest -v
pip check

# Frontend checks (from frontend/)
npm run lint
npm run build
```

## Pull Request Process

1. Fill out `.github/PULL_REQUEST_TEMPLATE.md` completely, including actual test commands and results.
2. Link the related GitHub Issue (`Closes #...`).
3. Ensure no `.venv/`, `node_modules/`, `.env`, databases, datasets, or models are staged.
4. Request review from your teammate. AI agents cannot self-approve or merge pull requests.

## Recommended GitHub Repository Settings

When hosted on GitHub, maintainers should enable:
- **Branch protection / Ruleset on `main`:**
  - Require a pull request before merging (at least 1 human approval).
  - Require status checks to pass (`Backend (Lint, Test, Audit)` and `Frontend (Lint, Build, Audit)`).
  - Disallow force pushes and branch deletions.
- **Labels:** `feature`, `bug`, `security`, `documentation`, `testing`, `backend`, `frontend`, `machine-learning`, `infrastructure`, `blocked`, `needs-review`, `breaking-change`.
- **Project Board Columns:** `Backlog`, `Ready`, `In Progress`, `In Review`, `Blocked`, `Done`.

See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community expectations.
