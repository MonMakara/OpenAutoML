# ADR-004: Feature-Based Full-Stack Collaboration & AI Governance

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

OpenAutoML is built by two human developers, each working with an independent AI coding agent. Permanent layer ownership (e.g., one developer only doing ML and the other only doing API/UI) creates handoff bottlenecks, uneven workloads, and implicit contract drift. Meanwhile, uncoordinated AI agents risk editing shared files simultaneously or drifting outside task scope.

## Decision

1. Adopt **feature-based full-stack ownership**: either developer may work across frontend, backend, ML, DB, tests, and docs for their assigned feature.
2. Use **GitHub Issues** as the single source of truth for task assignment and scope (never a shared markdown status file edited concurrently by agents).
3. Establish root `AGENTS.md` plus scoped `backend/AGENTS.md` and `frontend/AGENTS.md` defining mandatory task lifecycles, shared-component coordination rules, and prohibited actions.
4. Require one dedicated branch per task and teammate PR review before merging into `main`.

## Alternatives Considered

1. **Permanent layer split (Developer 1 = ML, Developer 2 = API/Frontend):** Rejected—causes waiting bottlenecks and makes vertical feature delivery harder.
2. **Unstructured collaboration without `AGENTS.md`:** Rejected—increases merge conflicts, scope creep, and inconsistent security/testing practices between independent AI agents.

## Consequences

- **Positive:** Both developers can deliver complete user-facing features independently with consistent AI-agent behavior and explicit conflict checks on shared contracts.
- **Negative:** Requires discipline to open scoped issues and coordinate edits to shared schemas/config before coding.
