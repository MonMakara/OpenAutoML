"""Step 14 tests for capability-aware checkpoint and resume registry (AML-110)."""

from app.jobs.models import JobStatus, JobType
from app.jobs.resume import (
    ResumeCapability,
    evaluate_resume_eligibility,
    get_resume_capability,
)


def test_resume_capability_registry_is_honest_and_validates_compatibility() -> None:
    opt_spec = get_resume_capability(JobType.OPTIMIZATION.value)
    assert opt_spec.capability == ResumeCapability.CONTINUATION_FROM_COMPLETED_UNITS
    assert opt_spec.preserves_completed_units is True
    assert "optuna" in opt_spec.disclosure.lower()

    tr_spec = get_resume_capability(JobType.TRAINING.value)
    assert tr_spec.capability == ResumeCapability.RESTART_FROM_BEGINNING
    assert "cannot resume mid-estimator" in tr_spec.disclosure.lower()

    ok = evaluate_resume_eligibility(
        job_type=JobType.OPTIMIZATION.value,
        status=JobStatus.INTERRUPTED.value,
        expected_dataset_checksum="a" * 64,
        current_dataset_checksum="a" * 64,
    )
    assert ok["eligible"] is True
    assert ok["is_exact_checkpoint"] is False

    # Dataset checksum drift blocks resume
    drift = evaluate_resume_eligibility(
        job_type=JobType.OPTIMIZATION.value,
        status=JobStatus.INTERRUPTED.value,
        expected_dataset_checksum="a" * 64,
        current_dataset_checksum="b" * 64,
    )
    assert drift["eligible"] is False and "checksum" in drift["reason"].lower()

    # Immutable evaluation blocked
    imm = evaluate_resume_eligibility(
        job_type=JobType.EVALUATION.value,
        status=JobStatus.COMPLETED.value,
        is_immutable=True,
    )
    assert imm["eligible"] is False
