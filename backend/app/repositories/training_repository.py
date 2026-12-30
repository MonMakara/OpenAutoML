"""SQLAlchemy repository for training runs, candidate executions, and internal artifacts."""

from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.ml_engine.training.common import CandidateStatus, TrainingRunStatus, TrainingStage
from app.models.dataset import utc_now
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun

DEFAULT_RUN_LIST_LIMIT = 20
MAX_RUN_LIST_LIMIT = 100

ACTIVE_RUN_STATUSES: tuple[str, ...] = (
    TrainingRunStatus.PENDING.value,
    TrainingRunStatus.RUNNING.value,
    TrainingRunStatus.CANCELLING.value,
)


@dataclass(frozen=True)
class TrainingRunCreateParams:
    experiment_id: str
    snapshot_id: str | None
    dataset_id: str
    dataset_checksum: str
    split_id: str
    name: str
    problem_type: str
    profile: str
    primary_metric: str
    total_candidates: int
    total_folds: int
    run_config_json: str
    snapshot_json: str


@dataclass(frozen=True)
class TrainingCandidateCreateParams:
    training_run_id: str
    execution_order: int
    model_id: str
    display_name: str
    label: str
    is_baseline: bool
    primary_metric_name: str
    hyperparameters_json: str


@dataclass(frozen=True)
class TrainingArtifactCreateParams:
    training_run_id: str
    candidate_id: str
    experiment_id: str
    dataset_id: str
    dataset_checksum: str
    split_id: str
    model_id: str
    storage_key: str
    sha256_checksum: str
    size_bytes: int
    refit_partitions_json: str
    refit_row_count: int
    held_out_test_row_count: int
    metadata_json: str


class SQLAlchemyTrainingRepository:
    """Repository managing SQLite/PostgreSQL persistence for training runs (never commits)."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create_run(self, params: TrainingRunCreateParams) -> TrainingRun:
        rec = TrainingRun(
            experiment_id=params.experiment_id,
            snapshot_id=params.snapshot_id,
            dataset_id=params.dataset_id,
            dataset_checksum=params.dataset_checksum,
            split_id=params.split_id,
            name=params.name,
            problem_type=params.problem_type,
            profile=params.profile,
            primary_metric=params.primary_metric,
            total_candidates=params.total_candidates,
            total_folds=params.total_folds,
            run_config_json=params.run_config_json,
            snapshot_json=params.snapshot_json,
        )
        self._session.add(rec)
        self._session.flush()
        return rec

    def create_candidate(self, params: TrainingCandidateCreateParams) -> TrainingCandidate:
        rec = TrainingCandidate(
            training_run_id=params.training_run_id,
            execution_order=params.execution_order,
            model_id=params.model_id,
            display_name=params.display_name,
            label=params.label,
            is_baseline=params.is_baseline,
            primary_metric_name=params.primary_metric_name,
            hyperparameters_json=params.hyperparameters_json,
        )
        self._session.add(rec)
        self._session.flush()
        return rec

    def get_run(self, run_id: str) -> TrainingRun | None:
        return self._session.get(TrainingRun, run_id)

    def list_runs(
        self,
        *,
        experiment_id: str | None = None,
        dataset_id: str | None = None,
        problem_type: str | None = None,
        status: str | None = None,
        limit: int = DEFAULT_RUN_LIST_LIMIT,
        offset: int = 0,
    ) -> tuple[list[TrainingRun], int]:
        bounded_limit = max(1, min(limit, MAX_RUN_LIST_LIMIT))
        bounded_offset = max(0, offset)

        stmt = select(TrainingRun)
        cnt_stmt = select(func.count(TrainingRun.id))
        if experiment_id:
            stmt = stmt.where(TrainingRun.experiment_id == experiment_id)
            cnt_stmt = cnt_stmt.where(TrainingRun.experiment_id == experiment_id)
        if dataset_id:
            stmt = stmt.where(TrainingRun.dataset_id == dataset_id)
            cnt_stmt = cnt_stmt.where(TrainingRun.dataset_id == dataset_id)
        if problem_type:
            stmt = stmt.where(TrainingRun.problem_type == problem_type)
            cnt_stmt = cnt_stmt.where(TrainingRun.problem_type == problem_type)
        if status:
            stmt = stmt.where(TrainingRun.status == status)
            cnt_stmt = cnt_stmt.where(TrainingRun.status == status)

        total = int(self._session.scalar(cnt_stmt) or 0)
        rows = list(
            self._session.scalars(
                stmt.order_by(TrainingRun.created_at.desc(), TrainingRun.id.desc())
                .limit(bounded_limit)
                .offset(bounded_offset)
            )
        )
        return rows, total

    def count_active_runs(self) -> int:
        stmt = select(func.count(TrainingRun.id)).where(TrainingRun.status.in_(ACTIVE_RUN_STATUSES))
        return int(self._session.scalar(stmt) or 0)

    def list_active_runs(self) -> list[TrainingRun]:
        stmt = select(TrainingRun).where(TrainingRun.status.in_(ACTIVE_RUN_STATUSES))
        return list(self._session.scalars(stmt))

    def list_candidates(self, run_id: str) -> list[TrainingCandidate]:
        stmt = (
            select(TrainingCandidate)
            .where(TrainingCandidate.training_run_id == run_id)
            .order_by(TrainingCandidate.execution_order.asc())
        )
        return list(self._session.scalars(stmt))

    def get_candidate(self, run_id: str, candidate_id: str) -> TrainingCandidate | None:
        rec = self._session.get(TrainingCandidate, candidate_id)
        if rec is None or rec.training_run_id != run_id:
            return None
        return rec

    def update_run_fields(self, rec: TrainingRun, **fields: Any) -> TrainingRun:
        for key, val in fields.items():
            setattr(rec, key, val)
        rec.updated_at = utc_now()
        self._session.flush()
        return rec

    def update_candidate_fields(self, rec: TrainingCandidate, **fields: Any) -> TrainingCandidate:
        for key, val in fields.items():
            setattr(rec, key, val)
        rec.updated_at = utc_now()
        self._session.flush()
        return rec

    def mark_run_interrupted(self, rec: TrainingRun, reason: str) -> TrainingRun:
        now = utc_now()
        rec.status = TrainingRunStatus.INTERRUPTED.value
        rec.current_stage = TrainingStage.INTERRUPTED.value
        rec.error_message = reason
        rec.completed_at = now
        rec.updated_at = now
        for cand in self.list_candidates(rec.id):
            if cand.status in (CandidateStatus.PENDING.value, CandidateStatus.RUNNING.value):
                cand.status = CandidateStatus.CANCELLED.value
                cand.error_code = "Interrupted"
                cand.error_message = reason
                cand.updated_at = now
        self._session.flush()
        return rec

    def create_artifact(self, params: TrainingArtifactCreateParams) -> TrainingArtifact:
        rec = TrainingArtifact(
            training_run_id=params.training_run_id,
            candidate_id=params.candidate_id,
            experiment_id=params.experiment_id,
            dataset_id=params.dataset_id,
            dataset_checksum=params.dataset_checksum,
            split_id=params.split_id,
            model_id=params.model_id,
            storage_key=params.storage_key,
            sha256_checksum=params.sha256_checksum,
            size_bytes=params.size_bytes,
            refit_partitions_json=params.refit_partitions_json,
            refit_row_count=params.refit_row_count,
            held_out_test_row_count=params.held_out_test_row_count,
            metadata_json=params.metadata_json,
        )
        self._session.add(rec)
        self._session.flush()
        return rec

    def list_artifacts(self, run_id: str) -> list[TrainingArtifact]:
        stmt = (
            select(TrainingArtifact)
            .where(TrainingArtifact.training_run_id == run_id)
            .order_by(TrainingArtifact.created_at.desc())
        )
        return list(self._session.scalars(stmt))

    def get_artifact(self, artifact_id: str) -> TrainingArtifact | None:
        return self._session.get(TrainingArtifact, artifact_id)
