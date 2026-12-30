---
name: Development Task
about: Track a scoped, assignable engineering task for a developer and their AI agent
title: "[TASK] AML-XXX: Short task title"
labels: ["feature"]
assignees: ""
---

## Task Metadata

- **Task ID:** `AML-XXX`
- **Assigned Developer:** `@username`
- **Milestone:** (e.g., Milestone 2 / v0.1)
- **Suggested Branch:** `feature/aml-xxx-short-slug`

## Objective

Clearly explain what this task accomplishes and why it matters.

## Requirements

- [ ] Requirement 1
- [ ] Requirement 2

## Acceptance Criteria

- [ ] Criterion 1 (verifiable outcome)
- [ ] Criterion 2 (verifiable outcome)

## Dependencies

- Blocked by: (list issue IDs or `None`)
- Blocks: (list issue IDs or `None`)

## Expected Files & Shared Components Affected

- Files expected to change:
  - `path/to/file`
- Shared interfaces/components affected (check all that apply):
  - [ ] Application configuration (`backend/app/core/config.py`, `.env.example`)
  - [ ] Storage abstraction (`backend/app/core/storage.py`)
  - [ ] Database schema / migrations
  - [ ] Shared Pydantic schemas (`backend/app/schemas/`) or REST API contract
  - [ ] ML engine public interface (`backend/app/ml_engine/`)
  - [ ] Dependency manifests / lockfiles
  - [ ] CI/CD workflows (`.github/workflows/`)
  - [ ] Frontend shared API client / navigation / global styles
  - [ ] `AGENTS.md` or architecture documentation

## Security Considerations

- Untrusted input handling:
- Access/storage boundaries:
- Privacy / error handling:

## Testing Requirements

- [ ] Backend unit / integration tests (`pytest`)
- [ ] Security / edge-case regression tests
- [ ] Frontend lint & build (`npm run lint && npm run build`)

## Out of Scope

Explicitly list what must **not** be implemented in this task to prevent scope creep.
