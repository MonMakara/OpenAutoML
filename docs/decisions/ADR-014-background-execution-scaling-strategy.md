# ADR-014: Forward Scalability Strategy for Unified Background Execution

- **Status:** Accepted
- **Date:** 2026-12-31
- **Task:** `AML-110` (Milestone 11 — Step 32)
- **Supersedes:** None (extends [ADR-013](ADR-013-unified-background-execution-architecture.md))

---

## Context

Milestone 11 unified all OpenAutoML background workloads (`training`, `optimization`, `evaluation`, `explainability`, `refit`, and `report_generation`) on a durable, zero-external-infrastructure local foundation:

- **SQLite (WAL + foreign keys)** for durable job metadata, attempts, dependencies, events, and single-scheduler lease ownership (`0008_create_job_management_tables`).
- **In-process `ResourceAwareJobScheduler` + `PersistentJobQueue`** with atomic claiming (`BEGIN IMMEDIATE` CAS) and fencing tokens.
- **Isolated local subprocess workers (`UnifiedWorkerManager`)** using a fixed module allowlist, POSIX process groups, `/proc` PID start-tick guards, and BLAS thread caps.
- **`LocalStorageService`** for datasets, split manifests, fitted model artifacts, evaluation diagnostics, explainability results, and redacted worker logs.

OpenAutoML intentionally keeps zero mandatory external dependencies (no Redis, RabbitMQ, Celery, Kafka, or Kubernetes) so personal workstations, laptops, and student machines can run the platform cleanly out of the box. However, future institutional or multi-user deployments may eventually outgrow a single-node SQLite + local-subprocess topology.

## Decision

Preserve the clean seam boundaries established in `backend/app/jobs/` so that each infrastructure layer can be swapped incrementally **without** rewriting domain ML services, API contracts, or frontend UIs:

| Layer | Current Default (Local Workstation) | Seam / Interface Boundary | Future Scale-Out Target | Migration Trigger |
| --- | --- | --- | --- | --- |
| **Metadata & Queue Persistence** | SQLite (WAL) via SQLAlchemy 2.x + Alembic | `DatabaseManager`, `SQLAlchemyJobRepository` | PostgreSQL (`SELECT ... FOR UPDATE SKIP LOCKED`) | > 10 concurrent API writers or multi-host workers |
| **Job Queue & Scheduling** | `PersistentJobQueue` + single-scheduler `SchedulerLease` | `JobSubmissionSpec`, `ClaimedJob`, `ResourceAwareJobScheduler` | PostgreSQL-backed worker pool or optional broker adapter (e.g., Dramatiq/Celery/Redis) | Multiple independent scheduler/worker hosts |
| **Worker Execution** | `UnifiedWorkerManager` (local allowlisted `subprocess.Popen`) | Fixed `ALLOWED_WORKER_MODULES` + `OPENAUTOML_*` env contract + `HeartbeatOwnershipService` | Dedicated container/service workers polling `ClaimedJob` tickets over DB/broker | Heavy concurrent training/optimization exceeding one workstation's CPU/RAM |
| **Artifact & Log Storage** | `LocalStorageService` (canonical containment under `storage/`) | `StorageService` protocol (`save_stream`, `open_file`, `exists`, `delete_file`, `get_metadata`) | S3-compatible / GCS object storage implementation of `StorageService` | Multi-host workers requiring shared immutable artifact access |
| **Telemetry & Resource Control** | `SystemTelemetryCollector` (optional `psutil` + `/proc` + stdlib) + soft advisory indicators | `ResourceManager` + `/api/system/resources` payload | Per-container cgroups v2 hard memory/CPU enforcement + Prometheus exporter | Multi-tenant resource isolation requirements |

## Key Invariants Preserved Across Future Scaling

1. **Ownership Fencing Remains Mandatory:** Even with PostgreSQL or external brokers, every attempt must carry a cryptographic `ownership_token` checked on heartbeats and terminal writes so network partitions or slow workers can never overwrite newer attempts.
2. **Allowlisted Entrypoints Only:** Remote or containerized workers must continue executing only fixed internal workload entrypoints—never user-supplied shell strings or arbitrary commands.
3. **Artifact Integrity Verification:** Moving from `LocalStorageService` to object storage must preserve SHA-256 checksum verification prior to `joblib` loading and reference-aware cleanup rules (`JobStorageMaintenanceService`).
4. **ML Statistical & Held-Out Guards:** Auto-triggering held-out test evaluation via job chaining remains forbidden without explicit confirmation, and immutable held-out evaluation records remain non-retryable and non-overwritable regardless of execution backend.
5. **No Mandatory External Infrastructure for Local Users:** Any future PostgreSQL, broker, or container worker adapter must remain strictly optional; the default local workstation setup must always work with Python + SQLite + local filesystem only.

## Consequences

- **Positive:** Zero unnecessary complexity today; every critical boundary (`DatabaseManager`, `StorageService`, `SQLAlchemyJobRepository`, `UnifiedJobRuntime`) is already cleanly decoupled and tested.
- **Negative / Limitations Accepted Today:** Single-node SQLite write serialization caps extreme multi-host throughput, and local memory/CPU limits are soft advisory indicators rather than OS cgroup hard limits.
