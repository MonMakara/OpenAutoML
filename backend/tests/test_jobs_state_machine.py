"""Step 3 unit tests for the explicit job lifecycle state machine & fencing tokens (AML-110)."""

import pytest

from app.jobs.exceptions import JobOwnershipError, JobStateTransitionError
from app.jobs.models import TERMINAL_JOB_STATUSES, JobStatus, JobType
from app.jobs.state_machine import (
    generate_ownership_token,
    resolve_multi_unit_terminal_status,
    validate_retry_transition,
    validate_transition,
)


def test_happy_path_and_cancellation_transitions() -> None:
    tok = generate_ownership_token()
    assert len(tok) == 48

    assert validate_transition(JobStatus.PENDING, JobStatus.QUEUED) == JobStatus.QUEUED
    assert validate_transition(JobStatus.PENDING, JobStatus.BLOCKED) == JobStatus.BLOCKED
    assert validate_transition(JobStatus.BLOCKED, JobStatus.QUEUED) == JobStatus.QUEUED
    assert validate_transition(JobStatus.QUEUED, JobStatus.RUNNING) == JobStatus.RUNNING
    assert (
        validate_transition(
            JobStatus.RUNNING,
            JobStatus.COMPLETED,
            expected_token=tok,
            provided_token=tok,
            require_ownership=True,
        )
        == JobStatus.COMPLETED
    )
    assert validate_transition(JobStatus.RUNNING, JobStatus.CANCELLING) == JobStatus.CANCELLING
    assert validate_transition(JobStatus.CANCELLING, JobStatus.CANCELLED) == JobStatus.CANCELLED


def test_forbidden_transitions_and_stale_worker_fencing() -> None:
    active_tok = generate_ownership_token()
    stale_tok = generate_ownership_token()

    # Terminal states cannot return to RUNNING or flip to COMPLETED
    for terminal in TERMINAL_JOB_STATUSES:
        with pytest.raises(JobStateTransitionError):
            validate_transition(terminal, JobStatus.RUNNING)
        with pytest.raises(JobStateTransitionError):
            validate_transition(terminal, JobStatus.COMPLETED)

    # Cancelling job cannot write COMPLETED or PARTIALLY_COMPLETED
    with pytest.raises(JobStateTransitionError):
        validate_transition(JobStatus.CANCELLING, JobStatus.COMPLETED)
    with pytest.raises(JobStateTransitionError):
        validate_transition(
            JobStatus.CANCELLING,
            JobStatus.PARTIALLY_COMPLETED,
            job_type=JobType.TRAINING,
        )

    # Duplicate state transition rejected
    with pytest.raises(JobStateTransitionError, match="Duplicate"):
        validate_transition(JobStatus.RUNNING, JobStatus.RUNNING)

    # Evaluation does not support partially_completed
    with pytest.raises(JobStateTransitionError, match="partially_completed"):
        validate_transition(
            JobStatus.RUNNING,
            JobStatus.PARTIALLY_COMPLETED,
            job_type=JobType.EVALUATION,
        )

    # Stale or missing ownership token rejected
    with pytest.raises(JobOwnershipError):
        validate_transition(
            JobStatus.RUNNING,
            JobStatus.COMPLETED,
            expected_token=active_tok,
            provided_token=stale_tok,
            require_ownership=True,
        )
    with pytest.raises(JobOwnershipError):
        validate_transition(
            JobStatus.RUNNING,
            JobStatus.FAILED,
            expected_token=active_tok,
            provided_token=None,
            require_ownership=True,
        )


def test_retry_resume_and_multi_unit_partial_completion_rules() -> None:
    assert validate_retry_transition(JobStatus.FAILED) == JobStatus.QUEUED
    assert validate_retry_transition(JobStatus.INTERRUPTED) == JobStatus.QUEUED
    assert validate_retry_transition(JobStatus.TIMED_OUT) == JobStatus.QUEUED
    with pytest.raises(JobStateTransitionError):
        validate_retry_transition(JobStatus.COMPLETED)
    with pytest.raises(JobStateTransitionError):
        validate_retry_transition(JobStatus.CANCELLED)

    assert validate_retry_transition(JobStatus.CANCELLED, is_resume=True) == JobStatus.QUEUED
    assert (
        resolve_multi_unit_terminal_status(
            JobType.TRAINING, total_units=4, completed_units=3, failed_units=1
        )
        == JobStatus.PARTIALLY_COMPLETED
    )
    assert (
        resolve_multi_unit_terminal_status(
            JobType.EVALUATION, total_units=1, completed_units=1, failed_units=0
        )
        == JobStatus.COMPLETED
    )
    assert (
        resolve_multi_unit_terminal_status(
            JobType.TRAINING, total_units=4, completed_units=2, failed_units=0, cancelled=True
        )
        == JobStatus.CANCELLED
    )
