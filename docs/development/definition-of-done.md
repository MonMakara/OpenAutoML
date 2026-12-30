# Definition of Done (DoD)

A task is **not** done simply because code was generated. OpenAutoML distinguishes five explicit stages:

1. **Implemented** — Code and docs written locally on a task branch.
2. **Verified locally** — All relevant tests, linters, and builds executed locally and observed passing (or blockers explicitly documented).
3. **Ready for review** — Diff reviewed, PR opened with testing evidence and disclosed limitations.
4. **Reviewed** — Independently reviewed and approved by a human teammate (**an AI agent must never mark its own work as reviewed**).
5. **Merged** — CI green and merged into `main` via approved PR.

---

## Checklist Before Marking "Ready for Review"

- [ ] Every acceptance criterion in the linked GitHub Issue is satisfied.
- [ ] All changes live on a dedicated development branch (never committed directly to `main`).
- [ ] Every completed implementation step was validated and committed as one coherent Conventional Commit (no broken intermediate commits, no mega-commit).
- [ ] Existing functionality remains intact (no regressions).
- [ ] Relevant unit, integration, and security regression tests pass.
- [ ] Backend linting/formatting (`ruff check .`, `ruff format --check .`) passes.
- [ ] Frontend linting and build (`npm run lint`, `npm run build`) pass.
- [ ] Security impact and untrusted-input handling were reviewed.
- [ ] No secrets, `.env`, `.venv`, `node_modules`, datasets, models, or SQLite DBs are staged or committed.
- [ ] Shared interface changes were coordinated and documented.
- [ ] Relevant docs were updated to match actual behavior.
- [ ] Task report includes actual per-step commit hashes, validation results, and known limitations.
