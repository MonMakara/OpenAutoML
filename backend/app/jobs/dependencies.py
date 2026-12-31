"""Validated job dependency DAG manager with cycle detection and held-out guard (Step 17 / AML-110)."""

from dataclasses import dataclass
import json
from typing import Any

from app.core.database import DatabaseManager
from app.jobs.exceptions import JobDependencyError, JobNotFoundError
from app.jobs.models import JobStatus, JobSubmissionSpec, JobType
from app.repositories.job_repository import SQLAlchemyJobRepository

ALLOWED_DEPENDENCY_PARENTS: dict[JobType, frozenset[JobType]] = {
    JobType.TRAINING: frozenset({JobType.TRAINING, JobType.OPTIMIZATION}),
    JobType.OPTIMIZATION: frozenset({JobType.TRAINING, JobType.OPTIMIZATION}),
    JobType.REFIT: frozenset({JobType.TRAINING, JobType.OPTIMIZATION}),
    JobType.EVALUATION: frozenset({JobType.TRAINING, JobType.OPTIMIZATION, JobType.REFIT}),
    JobType.EXPLAINABILITY: frozenset(
        {JobType.TRAINING, JobType.OPTIMIZATION, JobType.REFIT, JobType.EVALUATION}
    ),
    JobType.REPORT_GENERATION: frozenset(
        {
            JobType.TRAINING,
            JobType.OPTIMIZATION,
            JobType.REFIT,
            JobType.EVALUATION,
            JobType.EXPLAINABILITY,
        }
    ),
}

UNSATISFIABLE_PARENT_STATUSES: frozenset[str] = frozenset(
    {
        JobStatus.FAILED.value,
        JobStatus.CANCELLED.value,
        JobStatus.TIMED_OUT.value,
        JobStatus.INTERRUPTED.value,
    }
)


@dataclass(frozen=True)
class DependencyEvaluation:
    """Evaluation summary of a job's upstream dependency statuses."""

    job_id: str
    satisfied: bool
    pending_parent_ids: list[str]
    failed_parent_ids: list[str]
    blocked_reason: str | None


def _is_held_out_evaluation_request(request_config: dict[str, Any] | None) -> bool:
    if not request_config:
        return False
    scope = str(request_config.get("evaluation_scope", "")).lower()
    split_role = str(request_config.get("split_role", "")).lower()
    return (
        scope in {"held_out_test", "test", "final_test"}
        or split_role == "test"
        or bool(request_config.get("is_held_out_test"))
    )


class JobDependencyManager:
    """Validates, persists, and evaluates DAG dependencies between background jobs."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    def _has_path(
        self,
        repo: SQLAlchemyJobRepository,
        start_job_id: str,
        target_job_id: str,
    ) -> bool:
        """DFS over upstream dependencies: returns True if target_job_id is an ancestor of start_job_id."""
        visited: set[str] = set()
        stack: list[str] = [start_job_id]
        while stack:
            current = stack.pop()
            if current == target_job_id:
                return True
            if current in visited:
                continue
            visited.add(current)
            for edge in repo.list_dependencies(current):
                if edge.depends_on_job_id not in visited:
                    stack.append(edge.depends_on_job_id)
        return False

    def validate_dependencies(
        self,
        *,
        child_job_id: str | None,
        child_job_type: JobType | str,
        dependency_job_ids: list[str],
        request_config: dict[str, Any] | None = None,
        confirmed_held_out_evaluation: bool = False,
    ) -> None:
        """Validate existence, compatibility, acyclic DAG structure, and held-out confirmation."""
        if not dependency_job_ids:
            return
        child_type = JobType(child_job_type)
        allowed_parents = ALLOWED_DEPENDENCY_PARENTS.get(child_type, frozenset())

        # Held-out test evaluation must NEVER be silently auto-triggered by job chaining.
        if (
            child_type == JobType.EVALUATION
            and _is_held_out_evaluation_request(request_config)
            and not confirmed_held_out_evaluation
        ):
            raise JobDependencyError(
                "Held-out test evaluation cannot be automatically triggered by a job dependency "
                "without explicit user confirmation (confirmed_held_out_evaluation=True)."
            )

        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            for parent_id in dependency_job_ids:
                if child_job_id is not None and parent_id == child_job_id:
                    raise JobDependencyError("A job cannot depend on itself.")
                parent = repo.get_job(parent_id)
                if parent is None:
                    raise JobDependencyError(f"Dependency job '{parent_id}' does not exist.")
                parent_type = JobType(parent.job_type)
                if parent_type not in allowed_parents:
                    raise JobDependencyError(
                        f"Job type '{child_type.value}' cannot depend on '{parent_type.value}'."
                    )
                if child_job_id is not None and self._has_path(repo, parent_id, child_job_id):
                    raise JobDependencyError(
                        f"Cyclic dependency detected: '{parent_id}' already depends on '{child_job_id}'."
                    )

    def validate_submission(self, spec: JobSubmissionSpec) -> None:
        """Validate all dependency rules for a new JobSubmissionSpec prior to enqueueing."""
        self.validate_dependencies(
            child_job_id=None,
            child_job_type=spec.job_type,
            dependency_job_ids=spec.dependency_job_ids,
            request_config=spec.request_config,
            confirmed_held_out_evaluation=spec.confirmed_held_out_evaluation,
        )

    def attach_dependencies(
        self,
        job_id: str,
        dependency_job_ids: list[str],
        *,
        required_statuses: tuple[str, ...] = ("completed", "partially_completed"),
        confirmed_held_out_evaluation: bool = False,
    ) -> list[str]:
        """Validate and attach dependency edges to an existing job; returns attached parent IDs."""
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Job '{job_id}' not found.")
            job_type = job.job_type
            req_cfg = json.loads(job.request_config_json) if job.request_config_json else {}

        self.validate_dependencies(
            child_job_id=job_id,
            child_job_type=job_type,
            dependency_job_ids=dependency_job_ids,
            request_config=req_cfg,
            confirmed_held_out_evaluation=confirmed_held_out_evaluation,
        )

        attached: list[str] = []
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Job '{job_id}' not found.")
            existing_parents = {e.depends_on_job_id for e in repo.list_dependencies(job_id)}
            for parent_id in dependency_job_ids:
                if parent_id not in existing_parents:
                    repo.add_dependency(
                        job_id,
                        parent_id,
                        required_statuses=required_statuses,
                    )
                    attached.append(parent_id)
            evaluation = self._evaluate_in_session(repo, job_id)
            if evaluation.failed_parent_ids and job.status in {
                JobStatus.PENDING.value,
                JobStatus.QUEUED.value,
                JobStatus.BLOCKED.value,
            }:
                repo.transition_job_status(
                    job,
                    JobStatus.FAILED,
                    error_code="dependency_failed",
                    error_message=evaluation.blocked_reason,
                )
            elif not evaluation.satisfied and job.status == JobStatus.PENDING.value:
                repo.transition_job_status(
                    job,
                    JobStatus.BLOCKED,
                    blocked_reason=evaluation.blocked_reason,
                )
            elif not evaluation.satisfied and job.status in {
                JobStatus.BLOCKED.value,
                JobStatus.QUEUED.value,
            }:
                repo.update_job_fields(job, blocked_reason=evaluation.blocked_reason)
        return attached

    def _evaluate_in_session(
        self, repo: SQLAlchemyJobRepository, job_id: str
    ) -> DependencyEvaluation:
        edges = repo.list_dependencies(job_id)
        if not edges:
            return DependencyEvaluation(
                job_id=job_id,
                satisfied=True,
                pending_parent_ids=[],
                failed_parent_ids=[],
                blocked_reason=None,
            )

        pending: list[str] = []
        failed: list[str] = []
        for edge in edges:
            parent = repo.get_job(edge.depends_on_job_id)
            required = set(json.loads(edge.required_statuses_json))
            if parent is None:
                failed.append(edge.depends_on_job_id)
            elif parent.status in required:
                continue
            elif parent.status in UNSATISFIABLE_PARENT_STATUSES:
                failed.append(parent.id)
            else:
                pending.append(parent.id)

        if failed:
            reason = f"Prerequisite job(s) failed or stopped: {', '.join(failed)}."
            return DependencyEvaluation(
                job_id=job_id,
                satisfied=False,
                pending_parent_ids=pending,
                failed_parent_ids=failed,
                blocked_reason=reason,
            )
        if pending:
            reason = f"Waiting for prerequisite job(s): {', '.join(pending)}."
            return DependencyEvaluation(
                job_id=job_id,
                satisfied=False,
                pending_parent_ids=pending,
                failed_parent_ids=[],
                blocked_reason=reason,
            )
        return DependencyEvaluation(
            job_id=job_id,
            satisfied=True,
            pending_parent_ids=[],
            failed_parent_ids=[],
            blocked_reason=None,
        )

    def evaluate_job_dependencies(self, job_id: str) -> DependencyEvaluation:
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            if repo.get_job(job_id) is None:
                raise JobNotFoundError(f"Job '{job_id}' not found.")
            return self._evaluate_in_session(repo, job_id)

    def get_dependency_summary(self, job_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            if repo.get_job(job_id) is None:
                raise JobNotFoundError(f"Job '{job_id}' not found.")
            upstream = []
            for edge in repo.list_dependencies(job_id):
                parent = repo.get_job(edge.depends_on_job_id)
                upstream.append(
                    {
                        "job_id": edge.depends_on_job_id,
                        "job_type": parent.job_type if parent else None,
                        "status": parent.status if parent else "missing",
                        "required_statuses": json.loads(edge.required_statuses_json),
                    }
                )
            downstream = []
            for edge in repo.list_dependents(job_id):
                child = repo.get_job(edge.job_id)
                downstream.append(
                    {
                        "job_id": edge.job_id,
                        "job_type": child.job_type if child else None,
                        "status": child.status if child else "missing",
                    }
                )
            ev = self._evaluate_in_session(repo, job_id)
            return {
                "job_id": job_id,
                "satisfied": ev.satisfied,
                "blocked_reason": ev.blocked_reason,
                "upstream": upstream,
                "downstream": downstream,
            }
