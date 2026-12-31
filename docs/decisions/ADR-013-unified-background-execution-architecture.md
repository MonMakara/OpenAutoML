# ADR-013: Unified Background Execution and Job Management Architecture

- **Status:** Accepted
- **Date:** 2026-12-31
- **Task:** AML-110 (Milestone 11)

---

## Context — Step 1 Background Infrastructure Audit

Inspection of all four existing background executors (`training_executor.py`, `optimization_executor.py`, `evaluation_executor.py`, `explainability_executor.py`) and `app/main.py` revealed concrete architectural and reliability gaps:

1. **Duplicated Subprocess Managers:** Four separate `*JobManager` classes duplicate process tracking (`_procs`, `_lock`), `_pid_is_alive`, startup recovery, cancellation, and shutdown.
2. **Siloed Concurrency Caps:** Each manager caps only its own workload (`1` training + `1` optimization + `1` evaluation + `2` explainability = up to **5 simultaneous heavy workers**), allowing CPU/RAM oversubscription on personal computers with no global limit or queue.
3. **No Persistent Queue:** Submitting concurrent workloads fails immediately with HTTP `409` instead of queueing durably in SQLite across application restarts.
4. **No Fencing Tokens or Heartbeats:** Workers rely solely on `worker_pid` without ownership tokens or process start-time verification, creating risks of PID reuse and stale workers overwriting newer attempts or cancelled runs.
5. **No Process-Group Isolation:** `proc.terminate()`/`proc.kill()` targets only the parent Python PID rather than an isolated process group (`start_new_session=True`, `os.killpg`).
6. **Subprocess Argument & Pipe Bugs:**
   - `EvaluationJobManager.submit()` passed `self._settings.database_url` (empty string under default SQLite config) instead of `self._settings.resolved_database_url`, and opened `stderr=subprocess.PIPE` without draining it (64 KiB pipe deadlock risk).
   - `ExplainabilityJobManager` lacked an exit watcher thread, `NUMEXPR_NUM_THREADS=1`, and blocked synchronously for up to 2s during `request_cancel()`.
7. **Missing Governance & Observability:** No unified execution timeouts, workload-aware retry policies, explicit resume capability registry, dependency DAG validation, structured bounded job events/logs, genuine system/worker telemetry, or reference-aware maintenance cleanup.

---

## Decision

Introduce a **single unified background execution & job management subsystem** inside OpenAutoML's modular monolith without requiring Redis, RabbitMQ, Celery, Kubernetes, or paid cloud services:

1. **Pure Execution Coordination Package (`backend/app/jobs/`):** Framework-agnostic (no `fastapi` or `starlette` imports) modules for unified job specs, explicit transactional state machine, durable SQLite queue with single-scheduler lease, resource-aware priority+aging scheduler, allowlisted subprocess worker manager, centralized resource limits, genuine OS/worker telemetry (optional `psutil` with native Linux `/proc` + stdlib fallbacks), heartbeat & ownership fencing, safe process-group cancellation, timeout enforcement, workload-aware retries, resume capability registry, idempotent startup recovery, graceful shutdown, validated dependency DAG, bounded structured events/logs, validated local execution settings, and reference-aware storage maintenance.
2. **Additive SQLite Persistence (Alembic `0008_create_job_management_tables`):** Add `background_jobs`, `job_attempts`, `job_dependencies`, `job_events`, and `scheduler_leases` revising `0007_create_explainability_tables`. Domain tables (`training_runs`, `optimization_runs`, `model_evaluations`, `explainability_runs`) remain authoritative for domain results — large domain payloads are never duplicated into generic job tables.
3. **Incremental Workload Migration:** Keep existing `/api/training/runs`, `/api/optimization/runs`, `/api/evaluations`, and `/api/explainability/runs` contracts 100% backward-compatible while routing their background execution through the unified `UnifiedJobRuntime` so every workload shares global queuing, scheduling, cancellation, timeouts, heartbeats, events, and Job Center visibility.
4. **Fixed Allowlisted Worker Entry Points:** The unified worker manager executes ONLY fixed internal Python modules (`app.services.training_worker`, `app.services.optimization_worker`, `app.services.evaluation_worker`, `app.services.explainability_worker`, and dedicated refit/report internal entrypoints) with validated UUID arguments — never arbitrary shell strings or user-supplied commands.

---

## Consequences

- **Positive:** Single source of truth for execution lifecycle, global resource safety on CPU-only personal computers, persistent queues across restarts, protection against stale workers and PID reuse, and full observability in the Job Center & System Resource Dashboard.
- **Trade-offs:** Single-scheduler deployment model enforced via SQLite lease (`scheduler_leases`); future multi-host scaling path (PostgreSQL + external queue + worker services + object storage) is preserved behind clean repository/queue/worker interfaces (documented in Step 32).
