"""Domain exceptions for unified background execution and job management (AML-110)."""


class JobError(Exception):
    """Base exception for all unified job management errors."""


class JobNotFoundError(JobError):
    """Raised when a requested job, attempt, or dependency does not exist."""


class JobConfigurationError(JobError):
    """Raised when job metadata, resource settings, or execution options are invalid."""


class JobStateTransitionError(JobError):
    """Raised when an invalid or unauthorized job status transition is attempted."""


class JobOwnershipError(JobError):
    """Raised when a stale or unauthorized worker attempts to mutate a job attempt."""


class JobQueueFullError(JobError):
    """Raised when the durable local job queue has reached its configured limit."""


class JobConcurrencyError(JobError):
    """Raised when global or per-job-type concurrency limits block immediate dispatch."""


class JobDependencyError(JobError):
    """Raised when job dependencies are missing, incompatible, cyclic, or failed."""


class JobRetryError(JobError):
    """Raised when a job is ineligible for retry or resume."""


class JobTimeoutError(JobError):
    """Raised when a queue, execution, heartbeat, or shutdown timeout expires."""


class SchedulerLeaseError(JobError):
    """Raised when a competing scheduler instance attempts to claim an active lease."""
