# ADR-001: Modular Monolith Architecture

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

OpenAutoML is built by a small team of two developers (each assisted by an AI coding agent) targeting beginners, students, and local-first execution on standard personal computers. We need clean module separation for parallel work and future scaling without operational overhead.

## Decision

Adopt a **modular monolith** architecture: one FastAPI backend (`backend/`) and one React + Vite frontend (`frontend/`), with strict internal boundaries between `api/`, `schemas/`, `services/`, `ml_engine/`, and `core/` (config, logging, storage, future database).

## Alternatives Considered

1. **Microservices (separate API, dataset service, ML worker service):** Rejected—adds deployment, networking, and debugging complexity unjustified for a 2-developer local-first platform.
2. **Flat script/route architecture (business & ML logic inside FastAPI routes):** Rejected—creates tight coupling, merge conflicts, and untestable ML code.

## Consequences

- **Positive:** Simple local setup, fast pytest execution, clear boundaries for parallel feature work, and easy extraction of background workers later.
- **Negative:** Developers must maintain discipline to enforce layer boundaries (mitigated via `AGENTS.md` and code review).
