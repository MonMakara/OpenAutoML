"""Step 13 tests: workload-aware retry policies, failure classes & held-out guard (AML-110)."""

from pathlib import Path

import pytest

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.jobs.exceptions import JobRetryError
from app.jobs.models import JobResourceSpec, JobStatus, JobSubmissionSpec, JobType
from app.jobs.queue import PersistentJobQueue
from app.jobs.retry import FailureCategory, RetryPolicyEngine, classify_failure
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_retry_policy_classifies_failures_and_guards_deterministic_and_held_out_jobs(
    tmp_path: Path,
) -> None:
    assert (
        classify_failure(status="failed", error_message="SHA-256 verification failed")
        == FailureCategory.CORRUPTED_ARTIFACT
    )
    assert (
        classify_failure(status="failed", error_message="Optional dependency 'shap' not installed")
        == FailureCategory.MISSING_DEPENDENCY
    )
    assert (
        classify_failure(status="failed", error_message="Worker exited unexpectedly (code -9)")
        == FailureCategory.TRANSIENT_INFRASTRUCTURE
    )
    assert classify_failure(status="interrupted") == FailureCategory.INTERRUPTED_EXECUTION

    db_url = f"sqlite:///{tmp_path / 'retry.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)
    q = PersistentJobQueue(db)
    engine = RetryPolicyEngine(db)

    # 1. Transient failure -> eligible for both auto & manual retry
    j_trans, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.TRAINING,
            display_name="Transient Train",
            entity_id="tr-trans",
            resource_spec=JobResourceSpec(max_retries=2),
        )
    )
    claim = q.claim_next_eligible(worker_id="w-1")
    assert claim is not None
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        job = repo.get_job(j_trans)
        assert job is not None
        repo.transition_job_status(
            job,
            JobStatus.FAILED,
            error_code="TRANSIENT_ERROR",
            error_message="Worker exited unexpectedly (code 137)",
        )
        dec = engine.evaluate_retry_eligibility(job, manual=False)
        assert (
            dec.eligible is True and dec.auto_retry_allowed is True and dec.backoff_seconds == 5.0
        )

    engine.schedule_retry(j_trans, manual=False)
    with db.session_scope() as session:
        assert SQLAlchemyJobRepository(session).get_job(j_trans).status == JobStatus.QUEUED.value  # type: ignore[union-attr]

    # 2. Corrupted artifact -> strictly NOT retriable (auto or manual)
    j_corrupt, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.EXPLAINABILITY, display_name="Corrupt XAI", entity_id="xai-c"
        )
    )
    q.claim_next_eligible(worker_id="w-2", allowed_job_types={"explainability"})
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        job = repo.get_job(j_corrupt)
        assert job is not None
        repo.transition_job_status(
            job,
            JobStatus.FAILED,
            error_code="INTEGRITY_ERROR",
            error_message="Artifact SHA-256 mismatch",
        )
    with pytest.raises(JobRetryError, match="non-retriable"):
        engine.schedule_retry(j_corrupt, manual=True)

    # 3. Held-out test evaluation -> NEVER automatically retried!
    j_held, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.EVALUATION,
            display_name="Held-Out Eval",
            entity_id="ev-held",
            request_config={"evaluation_source": "held_out_test"},
        )
    )
    q.claim_next_eligible(worker_id="w-3", allowed_job_types={"evaluation"})
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        job = repo.get_job(j_held)
        assert job is not None
        repo.transition_job_status(job, JobStatus.INTERRUPTED, error_message="Server restarted")
    with pytest.raises(JobRetryError, match="never retried automatically"):
        engine.schedule_retry(j_held, manual=False)
    # Explicit manual retry IS allowed when the evaluation did not complete/become immutable
    engine.schedule_retry(j_held, manual=True, reason="Verified incomplete held-out eval")
    db.dispose()
