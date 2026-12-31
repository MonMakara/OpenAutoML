"""Workload-aware retry policies with failure classification & held-out guards (Step 13)."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
import json

from app.core.database import DatabaseManager
from app.jobs.exceptions import JobNotFoundError, JobRetryError
from app.jobs.models import JobStatus, JobType
from app.models.dataset import utc_now
from app.models.evaluation import ModelEvaluation
from app.models.job import BackgroundJob
from app.repositories.job_repository import SQLAlchemyJobRepository


class FailureCategory(StrEnum):
    TRANSIENT_INFRASTRUCTURE = "transient_infrastructure"
    INTERRUPTED_EXECUTION = "interrupted_execution"
    INVALID_CONFIGURATION = "invalid_configuration"
    INVALID_DATASET = "invalid_dataset"
    MISSING_DEPENDENCY = "missing_dependency"
    MODEL_INCOMPATIBILITY = "model_incompatibility"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    CORRUPTED_ARTIFACT = "corrupted_artifact"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


AUTO_RETRIABLE_CATEGORIES: frozenset[FailureCategory] = frozenset(
    {
        FailureCategory.TRANSIENT_INFRASTRUCTURE,
        FailureCategory.INTERRUPTED_EXECUTION,
    }
)

NON_RETRIABLE_CATEGORIES: frozenset[FailureCategory] = frozenset(
    {
        FailureCategory.INVALID_CONFIGURATION,
        FailureCategory.INVALID_DATASET,
        FailureCategory.MISSING_DEPENDENCY,
        FailureCategory.MODEL_INCOMPATIBILITY,
        FailureCategory.CORRUPTED_ARTIFACT,
        FailureCategory.CANCELLED,
    }
)


@dataclass(frozen=True)
class RetryDecision:
    eligible: bool
    auto_retry_allowed: bool
    category: str
    backoff_seconds: float
    reason: str


def classify_failure(
    *,
    status: str,
    error_code: str | None = None,
    error_message: str | None = None,
) -> FailureCategory:
    """Classify a job failure into an explicit retry-policy category."""
    if status == JobStatus.CANCELLED.value:
        return FailureCategory.CANCELLED
    if status == JobStatus.INTERRUPTED.value:
        return FailureCategory.INTERRUPTED_EXECUTION

    code = (error_code or "").upper()
    msg = (error_message or "").lower()

    if "SHA-256" in (error_message or "") or "tamper" in msg or "INTEGRITY" in code:
        return FailureCategory.CORRUPTED_ARTIFACT
    if "DEPENDENCY" in code or "not installed" in msg or "optional dependency" in msg:
        return FailureCategory.MISSING_DEPENDENCY
    if "VALIDATION" in code or "INVALID_CONFIG" in code or "INVALID_REQUEST" in code:
        return FailureCategory.INVALID_CONFIGURATION
    if "DATASET" in code or "missing required feature" in msg or "malformed" in msg:
        return FailureCategory.INVALID_DATASET
    if "COMPATIBILITY" in code or "incompatible" in msg or "unsupported model" in msg:
        return FailureCategory.MODEL_INCOMPATIBILITY
    if "MEMORY" in code or "TIMEOUT" in code or "out of memory" in msg or "memoryerror" in msg:
        return FailureCategory.RESOURCE_EXHAUSTION
    if (
        "DATABASE_LOCK" in code
        or "TRANSIENT" in code
        or "database is locked" in msg
        or "worker exited unexpectedly" in msg
        or "connection reset" in msg
        or "temporarily unavailable" in msg
    ):
        return FailureCategory.TRANSIENT_INFRASTRUCTURE
    return FailureCategory.UNKNOWN


def compute_backoff_seconds(
    attempt_number: int, *, base_seconds: float = 5.0, max_seconds: float = 120.0
) -> float:
    exp = max(0, int(attempt_number) - 1)
    return float(min(max_seconds, base_seconds * (2**exp)))


class RetryPolicyEngine:
    """Evaluates and schedules safe workload-aware retries without duplicating immutable outputs."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        *,
        base_backoff_seconds: float = 5.0,
        max_backoff_seconds: float = 120.0,
        domain_reset_hook: Callable[[str, str], None] | None = None,
    ) -> None:
        self._db = db_manager
        self._base_backoff = base_backoff_seconds
        self._max_backoff = max_backoff_seconds
        self._domain_reset_hook = domain_reset_hook

    def evaluate_retry_eligibility(
        self,
        job: BackgroundJob,
        *,
        manual: bool = False,
        evaluation_record: ModelEvaluation | None = None,
    ) -> RetryDecision:
        """Determine whether a job may be retried automatically or manually."""
        status = JobStatus(job.status)
        category = classify_failure(
            status=job.status, error_code=job.error_code, error_message=job.error_message
        )

        if status in {JobStatus.COMPLETED, JobStatus.PARTIALLY_COMPLETED}:
            return RetryDecision(
                eligible=False,
                auto_retry_allowed=False,
                category=category.value,
                backoff_seconds=0.0,
                reason=f"Job already finished in '{status.value}' state; retrying is blocked.",
            )

        if status == JobStatus.CANCELLED:
            return RetryDecision(
                eligible=False,
                auto_retry_allowed=False,
                category=category.value,
                backoff_seconds=0.0,
                reason="Cancelled jobs are never automatically retried (use explicit resume if supported).",
            )

        if status not in {JobStatus.FAILED, JobStatus.INTERRUPTED, JobStatus.TIMED_OUT}:
            return RetryDecision(
                eligible=False,
                auto_retry_allowed=False,
                category=category.value,
                backoff_seconds=0.0,
                reason=f"Job in '{status.value}' status is not eligible for retry.",
            )

        # Held-out test evaluation protection (Milestone 9 immutability & test reuse guard)
        if job.job_type == JobType.EVALUATION.value:
            req_cfg = json.loads(job.request_config_json or "{}")
            eval_src = req_cfg.get("evaluation_source") or (
                evaluation_record.evaluation_source if evaluation_record is not None else None
            )
            if evaluation_record is not None and (
                evaluation_record.is_immutable or evaluation_record.status == "completed"
            ):
                return RetryDecision(
                    eligible=False,
                    auto_retry_allowed=False,
                    category=category.value,
                    backoff_seconds=0.0,
                    reason=(
                        "Evaluation record is already completed/immutable; retry blocked to "
                        "prevent duplicate held-out test records."
                    ),
                )
            if eval_src == "held_out_test" and not manual:
                return RetryDecision(
                    eligible=False,
                    auto_retry_allowed=False,
                    category=category.value,
                    backoff_seconds=0.0,
                    reason=(
                        "Final held-out test evaluations are never retried automatically; "
                        "review evaluation state before triggering an explicit manual retry."
                    ),
                )

        if category in NON_RETRIABLE_CATEGORIES:
            return RetryDecision(
                eligible=False,
                auto_retry_allowed=False,
                category=category.value,
                backoff_seconds=0.0,
                reason=f"Failure category '{category.value}' is deterministic and non-retriable.",
            )

        max_attempts = int(job.max_retries) + 1
        if not manual and int(job.attempt_number) >= max_attempts:
            return RetryDecision(
                eligible=True,
                auto_retry_allowed=False,
                category=category.value,
                backoff_seconds=0.0,
                reason=(
                    f"Automatic retry limit reached ({job.attempt_number}/{max_attempts} attempts)."
                ),
            )

        auto_ok = category in AUTO_RETRIABLE_CATEGORIES and int(job.attempt_number) < max_attempts
        backoff = (
            0.0
            if manual
            else compute_backoff_seconds(
                int(job.attempt_number),
                base_seconds=self._base_backoff,
                max_seconds=self._max_backoff,
            )
        )
        return RetryDecision(
            eligible=True,
            auto_retry_allowed=auto_ok,
            category=category.value,
            backoff_seconds=backoff,
            reason=(
                "Manual retry permitted after reviewing failure state."
                if manual
                else f"Transient/interrupted failure eligible for automatic retry (backoff {backoff:.1f}s)."
            ),
        )

    def schedule_retry(
        self,
        job_id: str,
        *,
        manual: bool = True,
        reason: str | None = None,
    ) -> RetryDecision:
        """Validate eligibility and move a failed/interrupted job back to QUEUED for a new attempt."""
        now = utc_now()
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Background job '{job_id}' not found.")

            ev_rec = (
                session.get(ModelEvaluation, job.entity_id)
                if job.job_type == JobType.EVALUATION.value
                else None
            )
            decision = self.evaluate_retry_eligibility(job, manual=manual, evaluation_record=ev_rec)
            if not decision.eligible or (not manual and not decision.auto_retry_allowed):
                raise JobRetryError(decision.reason)

            retry_reason = reason or decision.reason
            next_at = (
                now + timedelta(seconds=decision.backoff_seconds)
                if decision.backoff_seconds > 0
                else None
            )
            repo.transition_job_for_retry_or_resume(job, is_resume=False, reason=retry_reason)
            if next_at is not None:
                repo.update_job_fields(job, next_retry_at=next_at)

            job_type = job.job_type
            entity_id = job.entity_id
            repo.add_event(
                job_id=job_id,
                event_type="retry_scheduled",
                severity="warning",
                message=f"{'Manual' if manual else 'Automatic'} retry scheduled: {retry_reason}",
                details={
                    "category": decision.category,
                    "backoff_seconds": decision.backoff_seconds,
                    "previous_attempt": job.attempt_number,
                },
            )

        if self._domain_reset_hook is not None:
            self._domain_reset_hook(job_type, entity_id)
        return decision
