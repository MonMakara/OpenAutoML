# Contributing to OpenAutoML

Thank you for contributing to OpenAutoML! Both human developers and AI-assisted workflows follow the same engineering standards.

## Before You Start

1. Read [README.md](README.md), [AGENTS.md](AGENTS.md), and [docs/development/team-workflow.md](docs/development/team-workflow.md).
2. Confirm there is a **GitHub Issue** for your task with a single assigned owner.
3. Check if your task modifies any shared component listed in [AGENTS.md](AGENTS.md) and coordinate with your teammate first.

## Branching & Step-Based Commit Policy

- Never develop or commit directly to `main`.
- Create a dedicated branch per issue:
  - `feature/<id>-<slug>`
  - `fix/<id>-<slug>`
  - `security/<id>-<slug>`
  - `refactor/<id>-<slug>`
  - `docs/<id>-<slug>`
  - `chore/<id>-<slug>`
- **Mandatory step-based commits:** Every completed, validated implementation step that produces repository changes must result in **one logical Git commit** before moving to the next step. Do not wait until an entire milestone finishes, do not create commits for read-only steps, and never commit knowingly broken code.
- **Stage intentionally:** Stage only files belonging to the completed step (avoid blind `git add .`), preserve unrelated local changes untouched, and inspect `git diff --cached` before committing.
- **Use [Conventional Commits](https://www.conventionalcommits.org/):** `<type>(<scope>): <description>`
  - Allowed types: `feat`, `fix`, `refactor`, `test`, `docs`, `style`, `perf`, `security`, `build`, `ci`, `chore`.
  - Include the task ID (e.g., `Task: AML-010`) in the commit body when available.
  - Examples:
    - `feat(dataset): implement dataset upload endpoint`
    - `feat(database): configure SQLite connection`
    - `security(upload): prevent directory traversal`
    - `test(dataset): add invalid file validation tests`
    - `fix(analysis): handle empty numerical columns`
    - `docs(api): document dataset endpoints`
- **AI-agent commit boundary:** AI agents are authorized to create routine local commits for validated steps on their assigned development branch, but **pushing, merging, force-pushing, rewriting history, amending commits, creating releases, and changing remote settings always require explicit human authorization**.

## Local Verification Before Opening a Pull Request

Run all applicable quality gates locally:

```bash
# Backend checks (from backend/ with .venv active)
ruff check .
ruff format --check .
pytest -v
pip check

# Frontend checks (from frontend/)
npm test -- --run
npm run lint
npm run build
```

## Pull Request Process

1. Fill out `.github/PULL_REQUEST_TEMPLATE.md` completely, including actual test commands and results.
2. Link the related GitHub Issue (`Closes #...`).
3. Ensure no `.venv/`, `node_modules/`, `.env`, databases, datasets, or models are staged.
4. Request review from your teammate. AI agents cannot self-approve or merge pull requests.

## Recommended GitHub Repository Settings

For the GitHub repository (<https://github.com/MonMakara/OpenAutoML>), maintainers should configure:
- **Branch protection / Ruleset on `main`:**
  - Require a pull request before merging (at least 1 human approval).
  - Require status checks to pass (`Backend (Lint, Test, Audit)` and `Frontend (Lint, Build, Audit)`).
  - Disallow force pushes and branch deletions.
- **Labels:** `feature`, `bug`, `security`, `documentation`, `testing`, `backend`, `frontend`, `machine-learning`, `infrastructure`, `blocked`, `needs-review`, `breaking-change`.
- **Project Board Columns:** `Backlog`, `Ready`, `In Progress`, `In Review`, `Blocked`, `Done`.

See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community expectations.
