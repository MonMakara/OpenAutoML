"""Unified background execution and job management subsystem (Milestone 11 / AML-110).

Design boundary:
- Must never import `fastapi` or `starlette` so job scheduling, state machines,
  resource controls, telemetry, and worker supervision stay web-framework-agnostic
  and independently testable.
- Never executes arbitrary user-supplied commands; workers invoke fixed internal
  allowlisted Python entry points with validated UUID identifiers.
"""

from app.jobs.exceptions import (
    JobConcurrencyError,
    JobConfigurationError,
    JobDependencyError,
    JobError,
    JobNotFoundError,
    JobOwnershipError,
    JobQueueFullError,
    JobRetryError,
    JobStateTransitionError,
    JobTimeoutError,
    SchedulerLeaseError,
)

__all__ = [
    "JobConcurrencyError",
    "JobConfigurationError",
    "JobDependencyError",
    "JobError",
    "JobNotFoundError",
    "JobOwnershipError",
    "JobQueueFullError",
    "JobRetryError",
    "JobStateTransitionError",
    "JobTimeoutError",
    "SchedulerLeaseError",
]
