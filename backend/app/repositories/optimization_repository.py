"""SQLAlchemy repository for hyperparameter optimization runs, trials, and artifacts."""

from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.ml_engine.optimization.common import (
    ACTIVE_OPTIMIZATION_STATUSES,
    OptimizationRunStatus,
    OptimizationStage,
    TrialStatus,
)
from app.models.dataset import utc_now
from app.models.optimization import OptimizationArtifact, OptimizationRun, OptimizationTrial

DEFAULT_OPT_LIST_LIMIT = 20
MAX_OPT_LIST_LIMIT = 100
DEFAULT_TRIAL_LIST_LIMIT = 50
MAX_TRIAL_LIST_LIMIT = 250


@dataclass(frozen=True)
class OptimizationRunCreateParams:
    experiment_id: str
    snapshot_id: str | None
    dataset_id: str
    dataset_checksum: str
    split_id: str
    name: str
    problem_type: str
    profile: str
    method: str
    primary_metric: str
    direction: str
    max_trials: int
    total_folds: int
    run_config_json: str
    snapshot_json: str
    work_estimate_json: str | None = None


@dataclass(frozen=True)
class OptimizationTrialCreateParams:
    optimization_run_id: str
    trial_number: int
    model_id: str
    display_name: str
    is_baseline: bool
    is_default_reference: bool
    primary_metric_name: str
    hyperparameters_json: str
    status: str = TrialStatus.PENDING.value


@dataclass(frozen=True)
class OptimizationArtifactCreateParams:
    optimization_run_id: str
    trial_id: str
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


class SQLAlchemyOptimizationRepository:
    """Repository managing SQLite/PostgreSQL persistence for optimization runs (never commits)."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create_run(self, params: OptimizationRunCreateParams) -> OptimizationRun:
        rec = OptimizationRun(
            experiment_id=params.experiment_id,
            snapshot_id=params.snapshot_id,
            dataset_id=params.dataset_id,
            dataset_checksum=params.dataset_checksum,
            split_id=params.split_id,
            name=params.name,
            problem_type=params.problem_type,
            profile=params.profile,
            method=params.method,
            primary_metric=params.primary_metric,
            direction=params.direction,
            max_trials=params.max_trials,
            total_folds=params.total_folds,
            run_config_json=params.run_config_json,
            snapshot_json=params.snapshot_json,
            work_estimate_json=params.work_estimate_json,
        )
        self._session.add(rec)
        self._session.flush()
        return rec

    def get_run(self, run_id: str) -> OptimizationRun | None:
        return self._session.get(OptimizationRun, run_id)

    def list_runs(
        self,
        *,
        experiment_id: str | None = None,
        dataset_id: str | None = None,
        problem_type: str | None = None,
        status: str | None = None,
        method: str | None = None,
        limit: int = DEFAULT_OPT_LIST_LIMIT,
        offset: int = 0,
    ) -> tuple[list[OptimizationRun], int]:
        bounded_limit = max(1, min(limit, MAX_OPT_LIST_LIMIT))
        bounded_offset = max(0, offset)

        stmt = select(OptimizationRun)
        cnt_stmt = select(func.count(OptimizationRun.id))
        if experiment_id:
            stmt = stmt.where(OptimizationRun.experiment_id == experiment_id)
            cnt_stmt = cnt_stmt.where(OptimizationRun.experiment_id == experiment_id)
        if dataset_id:
            stmt = stmt.where(OptimizationRun.dataset_id == dataset_id)
            cnt_stmt = cnt_stmt.where(OptimizationRun.dataset_id == dataset_id)
        if problem_type:
            stmt = stmt.where(OptimizationRun.problem_type == problem_type)
            cnt_stmt = cnt_stmt.where(OptimizationRun.problem_type == problem_type)
        if status:
            stmt = stmt.where(OptimizationRun.status == status)
            cnt_stmt = cnt_stmt.where(OptimizationRun.status == status)
        if method:
            stmt = stmt.where(OptimizationRun.method == method)
            cnt_stmt = cnt_stmt.where(OptimizationRun.method == method)

        total = int(self._session.scalar(cnt_stmt) or 0)
        rows = list(
            self._session.scalars(
                stmt.order_by(OptimizationRun.created_at.desc(), OptimizationRun.id.desc())
                .limit(bounded_limit)
                .offset(bounded_offset)
            )
        )
        return rows, total

    def list_active_runs(self) -> list[OptimizationRun]:
        stmt = select(OptimizationRun).where(
            OptimizationRun.status.in_(ACTIVE_OPTIMIZATION_STATUSES)
        )
        return list(self._session.scalars(stmt))

    def update_run_fields(self, rec: OptimizationRun, **fields: Any) -> OptimizationRun:
        for k, v in fields.items():
            setattr(rec, k, v)
        rec.updated_at = utc_now()
        self._session.flush()
        return rec

    def create_trial(self, params: OptimizationTrialCreateParams) -> OptimizationTrial:
        rec = OptimizationTrial(
            optimization_run_id=params.optimization_run_id,
            trial_number=params.trial_number,
            model_id=params.model_id,
            display_name=params.display_name,
            is_baseline=params.is_baseline,
            is_default_reference=params.is_default_reference,
            primary_metric_name=params.primary_metric_name,
            hyperparameters_json=params.hyperparameters_json,
            status=params.status,
        )
        self._session.add(rec)
        self._session.flush()
        return rec

    def get_trial(self, run_id: str, trial_id: str) -> OptimizationTrial | None:
        rec = self._session.get(OptimizationTrial, trial_id)
        if rec is None or rec.optimization_run_id != run_id:
            return None
        return rec

    def get_trial_by_number(self, run_id: str, trial_number: int) -> OptimizationTrial | None:
        stmt = select(OptimizationTrial).where(
            OptimizationTrial.optimization_run_id == run_id,
            OptimizationTrial.trial_number == trial_number,
        )
        return self._session.scalar(stmt)

    def list_trials(
        self,
        run_id: str,
        *,
        model_id: str | None = None,
        status: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> tuple[list[OptimizationTrial], int]:
        stmt = select(OptimizationTrial).where(OptimizationTrial.optimization_run_id == run_id)
        cnt_stmt = select(func.count(OptimizationTrial.id)).where(
            OptimizationTrial.optimization_run_id == run_id
        )
        if model_id:
            stmt = stmt.where(OptimizationTrial.model_id == model_id)
            cnt_stmt = cnt_stmt.where(OptimizationTrial.model_id == model_id)
        if status:
            stmt = stmt.where(OptimizationTrial.status == status)
            cnt_stmt = cnt_stmt.where(OptimizationTrial.status == status)

        total = int(self._session.scalar(cnt_stmt) or 0)
        ordered = stmt.order_by(OptimizationTrial.trial_number.asc())
        if limit is not None:
            bounded_limit = max(1, min(limit, MAX_TRIAL_LIST_LIMIT))
            ordered = ordered.limit(bounded_limit).offset(max(0, offset))
        return list(self._session.scalars(ordered)), total

    def update_trial_fields(self, rec: OptimizationTrial, **fields: Any) -> OptimizationTrial:
        for k, v in fields.items():
            setattr(rec, k, v)
        rec.updated_at = utc_now()
        self._session.flush()
        return rec

    def mark_run_interrupted(self, rec: OptimizationRun, reason: str) -> OptimizationRun:
        now = utc_now()
        rec.status = OptimizationRunStatus.INTERRUPTED.value
        rec.current_stage = OptimizationStage.INTERRUPTED.value
        rec.error_message = reason
        rec.completed_at = now
        rec.updated_at = now
        trials, _ = self.list_trials(rec.id)
        for tr in trials:
            if tr.status in (TrialStatus.PENDING.value, TrialStatus.RUNNING.value):
                tr.status = TrialStatus.INTERRUPTED.value
                tr.error_code = "Interrupted"
                tr.error_message = reason
                tr.updated_at = now
        self._session.flush()
        return rec

    def create_artifact(self, params: OptimizationArtifactCreateParams) -> OptimizationArtifact:
        rec = OptimizationArtifact(
            optimization_run_id=params.optimization_run_id,
            trial_id=params.trial_id,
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

    def list_artifacts(self, run_id: str) -> list[OptimizationArtifact]:
        stmt = (
            select(OptimizationArtifact)
            .where(OptimizationArtifact.optimization_run_id == run_id)
            .order_by(OptimizationArtifact.created_at.desc())
        )
        return list(self._session.scalars(stmt))

    def get_artifact(self, artifact_id: str) -> OptimizationArtifact | None:
        return self._session.get(OptimizationArtifact, artifact_id)
