"""Capability-aware checkpoint & resume registry (Step 14 / AML-110)."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from app.jobs.models import JobStatus, JobType


class ResumeCapability(StrEnum):
    EXACT_CHECKPOINT = "exact_checkpoint"
    CONTINUATION_FROM_COMPLETED_UNITS = "continuation_from_completed_units"
    RESTART_FROM_BEGINNING = "restart_from_beginning"
    NONE = "none"


@dataclass(frozen=True)
class ResumeCapabilitySpec:
    job_type: str
    capability: ResumeCapability
    preserves_completed_units: bool
    unit_name: str | None
    disclosure: str
    eligible_statuses: tuple[str, ...]


RESUME_CAPABILITY_REGISTRY: dict[str, ResumeCapabilitySpec] = {
    JobType.OPTIMIZATION.value: ResumeCapabilitySpec(
        job_type=JobType.OPTIMIZATION.value,
        capability=ResumeCapability.CONTINUATION_FROM_COMPLETED_UNITS,
        preserves_completed_units=True,
        unit_name="optimization_trials",
        disclosure=(
            "Continues remaining hyperparameter optimization trials while preserving completed "
            "trial records, experiment snapshot, dataset checksum, and split manifest. Adaptive "
            "samplers (such as optional Optuna TPE) create a continuation study rather than an "
            "exact mid-iteration sampler checkpoint."
        ),
        eligible_statuses=(
            JobStatus.INTERRUPTED.value,
            JobStatus.CANCELLED.value,
            JobStatus.PARTIALLY_COMPLETED.value,
        ),
    ),
    JobType.TRAINING.value: ResumeCapabilitySpec(
        job_type=JobType.TRAINING.value,
        capability=ResumeCapability.RESTART_FROM_BEGINNING,
        preserves_completed_units=False,
        unit_name="candidate_models",
        disclosure=(
            "Arbitrary scikit-learn model fitting cannot resume mid-estimator from an exact "
            "interrupted state. Retrying restarts cleanly using the immutable experiment snapshot, "
            "split manifest, and random seed."
        ),
        eligible_statuses=(
            JobStatus.FAILED.value,
            JobStatus.INTERRUPTED.value,
            JobStatus.TIMED_OUT.value,
        ),
    ),
    JobType.EVALUATION.value: ResumeCapabilitySpec(
        job_type=JobType.EVALUATION.value,
        capability=ResumeCapability.RESTART_FROM_BEGINNING,
        preserves_completed_units=False,
        unit_name=None,
        disclosure=(
            "Read-only model evaluation restarts from the beginning on incomplete runs only; "
            "completed immutable held-out test evaluations cannot be resumed or overwritten."
        ),
        eligible_statuses=(
            JobStatus.FAILED.value,
            JobStatus.INTERRUPTED.value,
            JobStatus.TIMED_OUT.value,
        ),
    ),
    JobType.EXPLAINABILITY.value: ResumeCapabilitySpec(
        job_type=JobType.EXPLAINABILITY.value,
        capability=ResumeCapability.RESTART_FROM_BEGINNING,
        preserves_completed_units=False,
        unit_name="explanation_sections",
        disclosure=(
            "Explainability runs restart cleanly with the same artifact checksum, split manifest, "
            "and random seed; mid-method checkpointing is not claimed."
        ),
        eligible_statuses=(
            JobStatus.FAILED.value,
            JobStatus.INTERRUPTED.value,
            JobStatus.TIMED_OUT.value,
        ),
    ),
    JobType.REFIT.value: ResumeCapabilitySpec(
        job_type=JobType.REFIT.value,
        capability=ResumeCapability.RESTART_FROM_BEGINNING,
        preserves_completed_units=False,
        unit_name=None,
        disclosure="Development pipeline refit restarts cleanly from the locked split manifest.",
        eligible_statuses=(
            JobStatus.FAILED.value,
            JobStatus.INTERRUPTED.value,
            JobStatus.TIMED_OUT.value,
        ),
    ),
    JobType.REPORT_GENERATION.value: ResumeCapabilitySpec(
        job_type=JobType.REPORT_GENERATION.value,
        capability=ResumeCapability.RESTART_FROM_BEGINNING,
        preserves_completed_units=False,
        unit_name=None,
        disclosure="Report generation is deterministic and restarts cleanly from persisted state.",
        eligible_statuses=(
            JobStatus.FAILED.value,
            JobStatus.INTERRUPTED.value,
            JobStatus.TIMED_OUT.value,
        ),
    ),
}


def get_resume_capability(job_type: str) -> ResumeCapabilitySpec:
    spec = RESUME_CAPABILITY_REGISTRY.get(job_type)
    if spec is None:
        return ResumeCapabilitySpec(
            job_type=job_type,
            capability=ResumeCapability.NONE,
            preserves_completed_units=False,
            unit_name=None,
            disclosure="No resume support for this workload type.",
            eligible_statuses=(),
        )
    return spec


def evaluate_resume_eligibility(
    *,
    job_type: str,
    status: str,
    is_immutable: bool = False,
    expected_dataset_checksum: str | None = None,
    current_dataset_checksum: str | None = None,
) -> dict[str, Any]:
    """Evaluate whether a job can safely resume/continue without fabricating exact checkpoints."""
    spec = get_resume_capability(job_type)
    if is_immutable:
        return {
            "eligible": False,
            "capability": spec.capability.value,
            "is_exact_checkpoint": False,
            "reason": "Completed immutable records cannot be resumed or re-executed.",
            "disclosure": spec.disclosure,
        }
    if (
        expected_dataset_checksum
        and current_dataset_checksum
        and expected_dataset_checksum != current_dataset_checksum
    ):
        return {
            "eligible": False,
            "capability": spec.capability.value,
            "is_exact_checkpoint": False,
            "reason": "Dataset checksum changed since original run; resume blocked for safety.",
            "disclosure": spec.disclosure,
        }
    if spec.capability != ResumeCapability.CONTINUATION_FROM_COMPLETED_UNITS:
        return {
            "eligible": False,
            "capability": spec.capability.value,
            "is_exact_checkpoint": False,
            "reason": (
                f"Job type '{job_type}' supports '{spec.capability.value}', not mid-run "
                "checkpoint continuation. Use retry if eligible."
            ),
            "disclosure": spec.disclosure,
        }
    if status not in spec.eligible_statuses:
        return {
            "eligible": False,
            "capability": spec.capability.value,
            "is_exact_checkpoint": False,
            "reason": f"Status '{status}' is not eligible for continuation resume.",
            "disclosure": spec.disclosure,
        }
    return {
        "eligible": True,
        "capability": spec.capability.value,
        "is_exact_checkpoint": False,
        "preserves_completed_units": spec.preserves_completed_units,
        "unit_name": spec.unit_name,
        "reason": "Eligible for continuation resume preserving completed optimization trials.",
        "disclosure": spec.disclosure,
    }
