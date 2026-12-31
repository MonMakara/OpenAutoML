"""Repository for persistent model evaluation records (Milestone 9 / AML-090)."""

from dataclasses import dataclass
from typing import Any

from sqlalchemy import desc, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.database import DatabaseError
from app.ml_engine.evaluation.common import EvaluationSourceType, EvaluationStatus
from app.models.dataset import utc_now
from app.models.evaluation import ModelEvaluation

DEFAULT_EVAL_LIST_LIMIT = 20
MAX_EVAL_LIST_LIMIT = 100
_ACTIVE_EVAL_STATUSES = (
    EvaluationStatus.PENDING.value,
    EvaluationStatus.RUNNING.value,
    EvaluationStatus.CANCELLING.value,
)


@dataclass(frozen=True)
class ModelEvaluationCreateParams:
    experiment_id: str
    snapshot_id: str | None
    dataset_id: str
    dataset_checksum: str
    split_id: str
    training_run_id: str | None
    optimization_run_id: str | None
    candidate_or_trial_id: str | None
    artifact_id: str | None
    artifact_source: str | None
    model_id: str
    display_name: str
    name: str
    problem_type: str
    evaluation_source: str
    primary_metric: str
    idempotency_fingerprint: str
    evaluation_config_json: str
    threshold_config_json: str | None = None
    calibration_config_json: str | None = None
    software_versions_json: str | None = None
    status: str = EvaluationStatus.PENDING.value


class SQLAlchemyEvaluationRepository:
    """Service-owned transactional repository for `model_evaluations`."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, params: ModelEvaluationCreateParams) -> ModelEvaluation:
        now = utc_now()
        rec = ModelEvaluation(
            experiment_id=params.experiment_id,
            snapshot_id=params.snapshot_id,
            dataset_id=params.dataset_id,
            dataset_checksum=params.dataset_checksum,
            split_id=params.split_id,
            training_run_id=params.training_run_id,
            optimization_run_id=params.optimization_run_id,
            candidate_or_trial_id=params.candidate_or_trial_id,
            artifact_id=params.artifact_id,
            artifact_source=params.artifact_source,
            model_id=params.model_id,
            display_name=params.display_name,
            name=params.name,
            problem_type=params.problem_type,
            evaluation_source=params.evaluation_source,
            primary_metric=params.primary_metric,
            status=params.status,
            is_immutable=False,
            idempotency_fingerprint=params.idempotency_fingerprint,
            evaluation_config_json=params.evaluation_config_json,
            threshold_config_json=params.threshold_config_json,
            calibration_config_json=params.calibration_config_json,
            software_versions_json=params.software_versions_json,
            warnings_json="[]",
            created_at=now,
            updated_at=now,
        )
        try:
            self._session.add(rec)
            self._session.flush()
            return rec
        except SQLAlchemyError as exc:
            raise DatabaseError("Failed to create model evaluation record.") from exc

    def get(self, evaluation_id: str) -> ModelEvaluation | None:
        try:
            return self._session.get(ModelEvaluation, evaluation_id)
        except SQLAlchemyError as exc:
            raise DatabaseError("Failed to fetch model evaluation record.") from exc

    def find_completed_by_fingerprint(self, fingerprint: str) -> ModelEvaluation | None:
        stmt = (
            select(ModelEvaluation)
            .where(
                ModelEvaluation.idempotency_fingerprint == fingerprint,
                ModelEvaluation.status == EvaluationStatus.COMPLETED.value,
            )
            .order_by(desc(ModelEvaluation.created_at), desc(ModelEvaluation.id))
            .limit(1)
        )
        try:
            return self._session.scalars(stmt).first()
        except SQLAlchemyError as exc:
            raise DatabaseError("Failed to check idempotent evaluation record.") from exc

    def list_held_out_for_split(
        self,
        *,
        dataset_id: str,
        split_id: str,
        exclude_evaluation_id: str | None = None,
    ) -> list[ModelEvaluation]:
        stmt = (
            select(ModelEvaluation)
            .where(
                ModelEvaluation.dataset_id == dataset_id,
                ModelEvaluation.split_id == split_id,
                ModelEvaluation.evaluation_source == EvaluationSourceType.HELD_OUT_TEST.value,
                ModelEvaluation.status == EvaluationStatus.COMPLETED.value,
            )
            .order_by(desc(ModelEvaluation.completed_at), desc(ModelEvaluation.id))
        )
        if exclude_evaluation_id:
            stmt = stmt.where(ModelEvaluation.id != exclude_evaluation_id)
        try:
            return list(self._session.scalars(stmt))
        except SQLAlchemyError as exc:
            raise DatabaseError("Failed to list prior held-out test evaluations.") from exc

    def list_evaluations(
        self,
        *,
        experiment_id: str | None = None,
        dataset_id: str | None = None,
        problem_type: str | None = None,
        evaluation_source: str | None = None,
        status: str | None = None,
        limit: int = DEFAULT_EVAL_LIST_LIMIT,
        offset: int = 0,
    ) -> tuple[list[ModelEvaluation], int]:
        bounded_limit = max(1, min(int(limit), MAX_EVAL_LIST_LIMIT))
        bounded_offset = max(0, int(offset))

        filters = []
        if experiment_id:
            filters.append(ModelEvaluation.experiment_id == experiment_id)
        if dataset_id:
            filters.append(ModelEvaluation.dataset_id == dataset_id)
        if problem_type:
            filters.append(ModelEvaluation.problem_type == problem_type)
        if evaluation_source:
            filters.append(ModelEvaluation.evaluation_source == evaluation_source)
        if status:
            filters.append(ModelEvaluation.status == status)

        count_stmt = select(func.count(ModelEvaluation.id))
        list_stmt = select(ModelEvaluation)
        for flt in filters:
            count_stmt = count_stmt.where(flt)
            list_stmt = list_stmt.where(flt)

        list_stmt = (
            list_stmt.order_by(desc(ModelEvaluation.created_at), desc(ModelEvaluation.id))
            .limit(bounded_limit)
            .offset(bounded_offset)
        )
        try:
            total = int(self._session.scalar(count_stmt) or 0)
            items = list(self._session.scalars(list_stmt))
            return items, total
        except SQLAlchemyError as exc:
            raise DatabaseError("Failed to list model evaluations.") from exc

    def list_active(self) -> list[ModelEvaluation]:
        stmt = select(ModelEvaluation).where(ModelEvaluation.status.in_(_ACTIVE_EVAL_STATUSES))
        try:
            return list(self._session.scalars(stmt))
        except SQLAlchemyError as exc:
            raise DatabaseError("Failed to list active model evaluations.") from exc

    def update_fields(self, rec: ModelEvaluation, **fields: Any) -> ModelEvaluation:
        if rec.is_immutable:
            raise DatabaseError(
                "Completed held-out evaluation record is immutable and cannot be overwritten."
            )
        for key, value in fields.items():
            setattr(rec, key, value)
        rec.updated_at = utc_now()
        try:
            self._session.flush()
            return rec
        except SQLAlchemyError as exc:
            raise DatabaseError("Failed to update model evaluation record.") from exc

    def mark_interrupted(self, rec: ModelEvaluation, message: str) -> ModelEvaluation:
        if rec.is_immutable:
            return rec
        now = utc_now()
        rec.status = EvaluationStatus.INTERRUPTED.value
        rec.error_message = message
        rec.completed_at = now
        rec.updated_at = now
        try:
            self._session.flush()
            return rec
        except SQLAlchemyError as exc:
            raise DatabaseError("Failed to mark model evaluation interrupted.") from exc
