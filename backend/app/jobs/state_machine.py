"""Explicit job lifecycle state machine with fencing tokens and partial completion rules."""

import hmac
import secrets

from app.jobs.exceptions import JobOwnershipError, JobStateTransitionError
from app.jobs.models import (
    PARTIAL_COMPLETION_JOB_TYPES,
    TERMINAL_JOB_STATUSES,
    JobStatus,
    JobType,
)

# Authoritative forward transition table (terminal states have no forward transitions).
ALLOWED_TRANSITIONS: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.PENDING: frozenset(
        {
            JobStatus.QUEUED,
            JobStatus.BLOCKED,
            JobStatus.CANCELLED,
            JobStatus.FAILED,
        }
    ),
    JobStatus.BLOCKED: frozenset(
        {
            JobStatus.QUEUED,
            JobStatus.CANCELLED,
            JobStatus.FAILED,
        }
    ),
    JobStatus.QUEUED: frozenset(
        {
            JobStatus.RUNNING,
            JobStatus.CANCELLED,
            JobStatus.TIMED_OUT,
            JobStatus.FAILED,
        }
    ),
    JobStatus.RUNNING: frozenset(
        {
            JobStatus.CANCELLING,
            JobStatus.COMPLETED,
            JobStatus.PARTIALLY_COMPLETED,
            JobStatus.FAILED,
            JobStatus.INTERRUPTED,
            JobStatus.TIMED_OUT,
        }
    ),
    JobStatus.CANCELLING: frozenset(
        {
            JobStatus.CANCELLED,
            JobStatus.FAILED,
            JobStatus.INTERRUPTED,
            JobStatus.TIMED_OUT,
        }
    ),
    JobStatus.COMPLETED: frozenset(),
    JobStatus.PARTIALLY_COMPLETED: frozenset(),
    JobStatus.FAILED: frozenset(),
    JobStatus.CANCELLED: frozenset(),
    JobStatus.INTERRUPTED: frozenset(),
    JobStatus.TIMED_OUT: frozenset(),
}

# Only non-completed, non-cancelled failures/interruptions may transition into a new retry attempt.
RETRIABLE_TERMINAL_STATUSES: frozenset[JobStatus] = frozenset(
    {
        JobStatus.FAILED,
        JobStatus.INTERRUPTED,
        JobStatus.TIMED_OUT,
    }
)

# Continuation resume may also resume a cancelled optimization run when explicitly requested by user.
RESUMABLE_TERMINAL_STATUSES: frozenset[JobStatus] = frozenset(
    {
        JobStatus.INTERRUPTED,
        JobStatus.CANCELLED,
        JobStatus.PARTIALLY_COMPLETED,
    }
)


def generate_ownership_token() -> str:
    """Generate a high-entropy execution fencing token for one job attempt."""
    return secrets.token_hex(24)


def verify_ownership_token(
    *,
    expected_token: str | None,
    provided_token: str | None,
) -> None:
    """Reject stale or unauthorized worker mutations using constant-time token comparison."""
    if not expected_token or not provided_token:
        raise JobOwnershipError(
            "Worker mutation rejected: missing active execution ownership token."
        )
    if not hmac.compare_digest(str(expected_token), str(provided_token)):
        raise JobOwnershipError(
            "Worker mutation rejected: stale or mismatched execution ownership token."
        )


def validate_transition(
    current: JobStatus | str,
    target: JobStatus | str,
    *,
    job_type: JobType | str | None = None,
    expected_token: str | None = None,
    provided_token: str | None = None,
    require_ownership: bool = False,
) -> JobStatus:
    """Validate a single lifecycle state transition and optional worker fencing token."""
    cur = JobStatus(str(current))
    nxt = JobStatus(str(target))

    if require_ownership:
        verify_ownership_token(expected_token=expected_token, provided_token=provided_token)

    if cur == nxt:
        raise JobStateTransitionError(
            f"Duplicate transition rejected: job is already in '{cur.value}' state."
        )

    if cur in TERMINAL_JOB_STATUSES:
        raise JobStateTransitionError(
            f"Forbidden transition '{cur.value}' -> '{nxt.value}': terminal job states are "
            "immutable except via an explicit new retry/resume attempt."
        )

    allowed = ALLOWED_TRANSITIONS.get(cur, frozenset())
    if nxt not in allowed:
        raise JobStateTransitionError(
            f"Invalid job state transition '{cur.value}' -> '{nxt.value}'. "
            f"Permitted next states: {sorted(s.value for s in allowed)}."
        )

    if nxt == JobStatus.PARTIALLY_COMPLETED and job_type is not None:
        jt = JobType(str(job_type))
        if jt not in PARTIAL_COMPLETION_JOB_TYPES:
            raise JobStateTransitionError(
                f"Job type '{jt.value}' does not support 'partially_completed' status."
            )

    return nxt


def validate_retry_transition(current: JobStatus | str, *, is_resume: bool = False) -> JobStatus:
    """Validate transitioning a terminal job into a fresh queued execution attempt."""
    cur = JobStatus(str(current))
    allowed = RESUMABLE_TERMINAL_STATUSES if is_resume else RETRIABLE_TERMINAL_STATUSES
    if cur not in allowed:
        mode = "resume" if is_resume else "retry"
        raise JobStateTransitionError(
            f"Cannot {mode} a job in '{cur.value}' status. "
            f"Eligible statuses: {sorted(s.value for s in allowed)}."
        )
    return JobStatus.QUEUED


def resolve_multi_unit_terminal_status(
    job_type: JobType | str,
    *,
    total_units: int,
    completed_units: int,
    failed_units: int,
    cancelled: bool = False,
    timed_out: bool = False,
) -> JobStatus:
    """Determine authoritative terminal status for multi-unit workloads (training/optimization)."""
    jt = JobType(str(job_type))
    if cancelled:
        return JobStatus.CANCELLED
    if timed_out:
        return JobStatus.TIMED_OUT
    if completed_units <= 0:
        return JobStatus.FAILED
    if failed_units > 0 or (total_units > 0 and completed_units < total_units):
        if jt in PARTIAL_COMPLETION_JOB_TYPES:
            return JobStatus.PARTIALLY_COMPLETED
        return JobStatus.FAILED
    return JobStatus.COMPLETED
