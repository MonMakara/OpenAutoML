# Team Workflow (Two Developers + Two Independent AI Agents)

OpenAutoML is developed by two full-stack developers, each assisted by an independent AI coding agent.

---

## 1. Feature-Based Ownership

- Developers own **vertical features or scoped tasks** (which may span frontend, API, ML engine, DB, tests, and docs) rather than permanently splitting "backend vs. frontend".
- **GitHub Issues** are the single authoritative source of truth for task assignment. Do **not** track concurrent task status in a shared repository file (to avoid unnecessary merge conflicts).
- Every task issue must specify: Task ID (`AML-XXX`), assigned developer, objective, acceptance criteria, dependencies, expected shared components affected, security considerations, testing requirements, and out-of-scope items.

---

## 2. Parallel Work & Conflict Prevention

1. **One task = one branch** (`feature/aml-xxx-slug`, `fix/aml-xxx-slug`, etc.).
2. **Git worktrees (optional):** When one developer runs two tasks or agents on the same machine, use `git worktree add ../OpenAutoML-aml-xxx -b feature/aml-xxx-slug` to keep working directories completely isolated.
3. **Avoid simultaneous edits to critical shared components:**
   - `backend/app/core/config.py`, `backend/app/core/storage.py`, `.env.example`
   - Database schemas & migrations
   - Shared Pydantic schemas (`backend/app/schemas/`) & API contracts
   - `backend/app/ml_engine/__init__.py` public exports
   - `requirements*.txt`, `package.json`, `package-lock.json`
   - `.github/workflows/ci.yml`
   - `frontend/src/services/api.js`, shared navigation, `frontend/src/index.css`
   - `AGENTS.md` and `docs/architecture/*`
4. **Coordination rule:** If Task B needs a shared schema or config change that Task A is already modifying, finish/merge Task A first or agree on the contract explicitly before both branches proceed.
5. **Conflict resolution:** Never allow an AI agent to silently guess which side wins in a semantic merge conflict. Human developers resolve semantic conflicts together.

---

## 3. Step-Based Development & Commit Workflow

OpenAutoML enforces a **mandatory step-based Git commit policy** for all development tasks.

### Before Starting a Task
1. Read `AGENTS.md` and relevant project documentation.
2. Verify the current Git branch and working tree (`git status`, `git branch`).
3. Confirm the assigned GitHub Issue (`AML-XXX`) and acceptance criteria, and check out a fresh task branch from `main`.
4. Divide the task into small, meaningful implementation steps.
5. Identify dependencies, security risks, and affected shared interfaces.

### Per-Step Implementation Loop
Every completed implementation step that produces repository changes must result in **exactly one logical Git commit**. Do not create commits for read-only investigation or planning steps, and do not accumulate an entire task or milestone into one commit.

For each implementation step:
1. Implement the step (including corresponding tests in the same step where practical).
2. Inspect the changes.
3. Run relevant tests, linters, and quality checks.
4. Fix any issues introduced by the step (never commit knowingly broken code; report blockers if validation fails).
5. Review `git diff`.
6. Stage **only** the files belonging to the completed step (avoid blind `git add .`; preserve any unrelated changes). When a milestone progress tracker exists under `docs/project/milestones/`, update it in the **same** step commit rather than making progress-only commits.
7. Create one Conventional Commit (`<type>(<scope>): <description>`, including task ID in the commit body when available).
8. Verify the commit succeeded (`git log -1`, `git status`).
9. Move on to the next step only after the current step is validated and committed.

### Session Recovery Across Interrupted AI Runs
For long multi-step milestones, keep a branch-local milestone progress tracker at `docs/project/milestones/M<N>_PROGRESS.md` (statuses: `Pending`, `In Progress`, `Completed`, `Blocked`). When resuming after an interruption, read `AGENTS.md` and the milestone progress record, inspect `git status` and `git log`, verify the last completed step, preserve any unfinished changes, and continue strictly from the first incomplete step without restarting finished work.

### Commit Granularity & Safety Rules
- Each commit should leave the repository in a consistent, passing, reviewable state.
- Avoid giant milestone commits, noisy single-file commits, empty commits, or splitting mutually dependent changes across broken intermediate commits.
- Never commit directly to `main`, never commit secrets/runtime artifacts, and never amend commits, rewrite history, or bypass Git hooks/checks without authorization.

### Automatic Local Commits vs. Human-Authorized Actions
- **Authorized automatically for AI agents:** Creating local commits on the assigned development branch after each validated step.
- **Requires explicit human developer authorization:** Pushing to remote repositories, merging branches, force-pushing, rewriting Git history, creating releases, and changing remote repository settings.

---

## 4. Pull Request & Review Flow

1. After all steps are committed, the AI agent delivers a final task report with a **per-step commit summary** (step number, completed work, actual commit hash, commit message, validation results, remaining issues).
2. The assigned developer reviews the full branch diff, pushes the branch, and opens a Pull Request using `.github/PULL_REQUEST_TEMPLATE.md`.
3. GitHub Actions CI runs backend and frontend checks automatically.
4. The **other developer** reviews and approves the PR before merging into `main`.
