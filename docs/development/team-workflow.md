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

## 3. Daily Collaboration Flow

1. Developer claims/creates a GitHub Issue (`AML-XXX`) and moves it to **In Progress**.
2. Developer opens a fresh branch from up-to-date `main`.
3. AI agent executes the 9-step lifecycle defined in root `AGENTS.md` (Read -> Check -> Analyze -> Plan -> Implement -> Validate -> Review -> Document -> Report).
4. Developer reviews the diff and opens a Pull Request using `.github/PULL_REQUEST_TEMPLATE.md`.
5. CI runs backend and frontend checks automatically.
6. The **other developer** reviews and approves the PR before merging into `main`.
