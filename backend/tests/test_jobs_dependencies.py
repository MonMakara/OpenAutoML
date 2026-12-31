"""Tests for validated job dependency DAG management (Step 17 / AML-110)."""

from pathlib import Path

import pytest

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.jobs.dependencies import JobDependencyManager
from app.jobs.exceptions import JobDependencyError
from app.jobs.models import JobStatus, JobSubmissionSpec, JobType
from app.jobs.queue import PersistentJobQueue
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_dependency_validation_cycles_compatibility_and_held_out_guard(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'deps.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)
    queue = PersistentJobQueue(db)
    deps = JobDependencyManager(db)

    train_id, _ = queue.enqueue(
        JobSubmissionSpec(job_type=JobType.TRAINING, display_name="Train", entity_id="tr-1")
    )
    refit_id, _ = queue.enqueue(
        JobSubmissionSpec(job_type=JobType.REFIT, display_name="Refit", entity_id="rf-1")
    )
    eval_id, _ = queue.enqueue(
        JobSubmissionSpec(
            job_type=JobType.EVALUATION,
            display_name="Held-out Eval",
            entity_id="ev-1",
            request_config={"evaluation_scope": "held_out_test"},
        )
    )
    report_id, _ = queue.enqueue(
        JobSubmissionSpec(
            job_type=JobType.REPORT_GENERATION,
            display_name="Report",
            entity_id="rp-1",
        )
    )

    # Self-dependency rejected
    with pytest.raises(JobDependencyError, match="depend on itself"):
        deps.attach_dependencies(train_id, [train_id])

    # Missing parent rejected
    with pytest.raises(JobDependencyError, match="does not exist"):
        deps.attach_dependencies(refit_id, ["nonexistent-job"])

    # Incompatible parent type rejected (refit cannot depend on report_generation)
    with pytest.raises(JobDependencyError, match="cannot depend on"):
        deps.attach_dependencies(refit_id, [report_id])

    # Held-out evaluation auto-trigger without explicit confirmation is BLOCKED (both submission & attach)
    held_out_spec = JobSubmissionSpec(
        job_type=JobType.EVALUATION,
        display_name="Auto Held-out Eval",
        entity_id="ev-2",
        request_config={"evaluation_scope": "held_out_test"},
        dependency_job_ids=[refit_id],
        confirmed_held_out_evaluation=False,
    )
    with pytest.raises(JobDependencyError, match="explicit user confirmation"):
        deps.validate_submission(held_out_spec)
    with pytest.raises(JobDependencyError, match="explicit user confirmation"):
        deps.attach_dependencies(eval_id, [refit_id], confirmed_held_out_evaluation=False)

    # Valid chain: train -> refit -> eval (confirmed) -> report
    deps.attach_dependencies(refit_id, [train_id])
    deps.attach_dependencies(eval_id, [refit_id], confirmed_held_out_evaluation=True)
    deps.attach_dependencies(report_id, [eval_id])

    # Multi-hop cycle rejected
    train_2_id, _ = queue.enqueue(
        JobSubmissionSpec(job_type=JobType.TRAINING, display_name="Train 2", entity_id="tr-2")
    )
    deps.attach_dependencies(train_2_id, [train_id])
    with pytest.raises(JobDependencyError, match="Cyclic dependency"):
        deps.attach_dependencies(train_id, [train_2_id])

    # Blocked reason reported while upstream is unfinished
    summary = deps.get_dependency_summary(refit_id)
    assert summary["satisfied"] is False
    assert train_id in (summary["blocked_reason"] or "")
    assert len(summary["upstream"]) == 1
    assert len(summary["downstream"]) == 1

    # Once train completes, refit dependency becomes satisfied
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        tr = repo.get_job(train_id)
        assert tr is not None
        repo.update_job_fields(tr, status=JobStatus.COMPLETED.value)

    ev = deps.evaluate_job_dependencies(refit_id)
    assert ev.satisfied is True
    assert ev.blocked_reason is None
