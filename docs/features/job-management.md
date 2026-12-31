# Unified Background Execution & Job Management (Milestone 11 / `AML-110`)

OpenAutoML runs computationally intensive machine learning workloads (`training`, `optimization`, `evaluation`, `explainability`, `refit`, and `report_generation`) through a unified, durable local job management layer—without requiring Redis, RabbitMQ, Celery, Kubernetes, or paid cloud services.

---

## 1. Architecture & Core Components

- **Pure Execution Core (`backend/app/jobs/`):** Web-agnostic modules (zero FastAPI/Starlette imports) covering:
  - `models.py`: 6 `JobType`s, 11 `JobStatus` states (`pending`, `queued`, `blocked`, `running`, `cancelling`, `completed`, `partially_completed`, `failed`, `cancelled`, `interrupted`, `timed_out`), priority levels (`low`/`normal`/`high`), and strict `JobSubmissionSpec` / `JobResourceSpec`.
  - `state_machine.py`: Explicit allowed transition table, immutable terminal states (except explicit new retry/resume attempts), and constant-time cryptographic `ownership_token` fencing.
  - `queue.py`: `PersistentJobQueue` backed by SQLite (WAL + foreign keys, Alembic migration `0008_create_job_management_tables`) with `BEGIN IMMEDIATE` atomic compare-and-swap claiming, single-scheduler lease enforcement, idempotency keys, and bounded queue capacity.
  - `scheduler.py`: Non-preemptive `ResourceAwareJobScheduler` enforcing global + per-workload concurrency limits, CPU worker budgets, priority ordering, linear anti-starvation aging, and blocked-job promotion/cascade failure.
  - `worker_manager.py`: `UnifiedWorkerManager` executing strictly from a fixed internal module allowlist (`ALLOWED_WORKER_MODULES`, `shell=False`), POSIX process-group isolation (`start_new_session=True`, `os.killpg`), Linux `/proc/<pid>/stat` start-tick PID reuse guards, anti-nested-parallelism BLAS thread caps (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS`), and bounded 256 KiB path-redacted attempt logs.
  - `resources.py`, `monitoring.py`, `heartbeat.py`, `cancellation.py`, `timeouts.py`, `retry.py`, `resume.py`, `recovery.py`, `shutdown.py`, `dependencies.py`, `events.py`, `settings_manager.py`, `maintenance.py`.
- **Runtime Coordinator (`backend/app/services/unified_job_runtime.py`):** `UnifiedJobRuntime` wires all 4 existing domain executors (`TrainingJobManager`, `OptimizationJobManager`, `EvaluationJobManager`, `ExplainabilityJobManager`) and `job_task_worker.py` into one shared scheduler, queue, worker pool, startup recovery, and graceful shutdown lifecycle inside `app/main.py`.

## 2. Database Schema (`0008_create_job_management_tables`)

- `background_jobs`: Durable job metadata, status, stage, progress, priority, fencing token, PID/start-ticks, heartbeat/timeout timestamps, resume capability, and execution summary.
- `job_attempts`: Per-attempt worker history (`attempt_number`, `ownership_token`, `worker_pid`, `exit_code`, redacted `log_storage_key`, `duration_seconds`).
- `job_dependencies`: Acyclic DAG edges validated for workload compatibility, DFS cycle rejection, and explicit held-out test confirmation.
- `job_events`: Paginated, redacted structured lifecycle events.
- `scheduler_leases`: Single-scheduler host ownership lease preventing duplicate local dispatchers.

## 3. REST API Endpoints

- `GET /api/jobs` — Paginated, filterable job list (`job_type`, `status`, `dataset_id`, `experiment_id`, `priority`) + status counters.
- `GET /api/jobs/{job_id}` — Full job detail, attempts, dependency graph, retry/resume eligibility, and workload route.
- `GET /api/jobs/{job_id}/status` — Lightweight polling status + genuine worker liveness (`healthy`, `heartbeat_stale_process_alive`, `process_dead`, `not_running`).
- `GET /api/jobs/{job_id}/events` — Paginated structured lifecycle events.
- `GET /api/jobs/{job_id}/logs` — Bounded, secret/path-redacted worker logs (stored attempt log or live active worker log).
- `GET /api/jobs/{job_id}/attempts` — Execution attempt history.
- `POST /api/jobs/{job_id}/cancel` — Safe `Running -> Cancelling -> Cancelled` process-group stop (or immediate queued cancel).
- `POST /api/jobs/{job_id}/retry` — Workload-aware manual retry (blocks completed/cancelled/deterministic/corrupted/immutable held-out evaluations).
- `POST /api/jobs/{job_id}/resume` — Capability-honest resume (optimization continues remaining trials preserving completed ones; other workloads honestly report clean restart).
- `GET /api/system/resources`, `GET /api/system/workers`, `GET /api/system/queue` — Genuine telemetry (`psutil` optional; native Linux `/proc` + stdlib fallback) with explicit scopes (`entire_system`, `application_process`, `worker_process`), hard vs soft limits, and bounded in-memory history.
- `GET /api/system/settings`, `PATCH /api/system/settings` — Validated live-apply local tuning settings with locked security controls.
- `POST /api/system/maintenance/cleanup` — Reference-aware cleanup of expired temp logs, expired attempt logs, and old job events without deleting active worker files or referenced datasets/splits/models/evaluations/XAI results.

## 4. Frontend Workspaces

- **Job Center (`#/jobs`):** Overview KPIs, status tabs, workload type filter, honest measurable progress (never fabricated percentages/ETAs), and strictly gated Cancel/Retry/Resume actions.
- **System Resources Dashboard (`#/system/resources`):** Scoped host/app/worker telemetry, zero-dependency SVG history chart, hard vs soft limits disclosure, live local settings editor, and safe storage cleanup trigger.
- **Job Detail Monitor (`#/jobs/<job_id>`):** Lifecycle & liveness summary, resume capability disclosure, dependency summary, attempt table, structured events, and redacted worker log viewer.

## 5. Honest Limitations & Future Scaling

- **Trust Model:** Designed for trusted local single-user workstations.
- **Soft Advisory Limits:** Local memory and CPU percentage thresholds are advisory indicators, not OS cgroup hard limits.
- **Forward Scaling:** See [ADR-013](../decisions/ADR-013-unified-background-execution-architecture.md) and [ADR-014](../decisions/ADR-014-background-execution-scaling-strategy.md) for the clean migration path to PostgreSQL, optional brokers, dedicated worker services, and object storage.
