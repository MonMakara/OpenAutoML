"""Step 2 unit tests for unified job models, statuses, and resource specs (AML-110)."""

from pydantic import ValidationError
import pytest

from app.jobs.models import (
    ACTIVE_JOB_STATUSES,
    JOB_STATUS_DEFINITIONS,
    PRIORITY_WEIGHTS,
    TERMINAL_JOB_STATUSES,
    JobPriority,
    JobResourceSpec,
    JobStatus,
    JobSubmissionSpec,
    JobType,
)


def test_job_status_sets_partition_all_statuses_cleanly() -> None:
    all_statuses = set(JobStatus)
    assert set(JOB_STATUS_DEFINITIONS.keys()) == all_statuses
    assert ACTIVE_JOB_STATUSES | TERMINAL_JOB_STATUSES == all_statuses
    assert ACTIVE_JOB_STATUSES.isdisjoint(TERMINAL_JOB_STATUSES)
    assert PRIORITY_WEIGHTS[JobPriority.HIGH] > PRIORITY_WEIGHTS[JobPriority.NORMAL]
    assert PRIORITY_WEIGHTS[JobPriority.NORMAL] > PRIORITY_WEIGHTS[JobPriority.LOW]


def test_job_submission_spec_validates_and_sanitizes_inputs() -> None:
    spec = JobSubmissionSpec(
        job_type=JobType.TRAINING,
        display_name="  Classification   Training Run  ",
        entity_id="run-123",
        priority=JobPriority.HIGH,
        dependency_job_ids=["dep-1", "dep-1", "dep-2"],
        resource_spec=JobResourceSpec(cpu_workers=2, blas_threads=1, timeout_seconds=600),
    )
    assert spec.display_name == "Classification Training Run"
    assert spec.dependency_job_ids == ["dep-1", "dep-2"]
    assert spec.resource_spec.cpu_workers == 2

    with pytest.raises(ValidationError):
        JobSubmissionSpec(
            job_type=JobType.TRAINING,
            display_name="Bad Entity",
            entity_id="../../etc/passwd",
        )

    with pytest.raises(ValidationError):
        JobResourceSpec(cpu_workers=64)

    with pytest.raises(ValidationError):
        JobSubmissionSpec(
            job_type=JobType.EVALUATION,
            display_name="Extra field rejected",
            entity_id="ev-1",
            unknown_field="nope",  # type: ignore[call-arg]
        )
