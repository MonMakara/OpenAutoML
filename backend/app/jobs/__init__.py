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
from app.jobs.models import (
    ACTIVE_JOB_STATUSES,
    CANCELLABLE_JOB_STATUSES,
    JOB_SCHEMA_VERSION,
    JOB_STATUS_DEFINITIONS,
    PARTIAL_COMPLETION_JOB_TYPES,
    PRIORITY_WEIGHTS,
    TERMINAL_JOB_STATUSES,
    JobAttemptView,
    JobEventView,
    JobPriority,
    JobResourceSpec,
    JobStatus,
    JobSubmissionSpec,
    JobSummaryView,
    JobType,
)

__all__ = [
    "ACTIVE_JOB_STATUSES",
    "CANCELLABLE_JOB_STATUSES",
    "JOB_SCHEMA_VERSION",
    "JOB_STATUS_DEFINITIONS",
    "PARTIAL_COMPLETION_JOB_TYPES",
    "PRIORITY_WEIGHTS",
    "TERMINAL_JOB_STATUSES",
    "JobAttemptView",
    "JobConcurrencyError",
    "JobConfigurationError",
    "JobDependencyError",
    "JobError",
    "JobEventView",
    "JobNotFoundError",
    "JobOwnershipError",
    "JobPriority",
    "JobQueueFullError",
    "JobResourceSpec",
    "JobRetryError",
    "JobStateTransitionError",
    "JobStatus",
    "JobSubmissionSpec",
    "JobSummaryView",
    "JobTimeoutError",
    "JobType",
    "SchedulerLeaseError",
]
