"""SQLAlchemy repository for ExplainabilityRun persistence (Milestone 10 / AML-100)."""

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.dataset import utc_now
from app.models.explainability import ExplainabilityRun

DEFAULT_XAI_LIST_LIMIT = 20
MAX_XAI_LIST_LIMIT = 100


class SQLAlchemyExplainabilityRepository:
    """Repository methods for `explainability_runs` (service owns transactions)."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, record: ExplainabilityRun) -> ExplainabilityRun:
        self._session.add(record)
        self._session.flush()
        return record

    def get(self, run_id: str) -> ExplainabilityRun | None:
        return self._session.get(ExplainabilityRun, run_id)

    def update_fields(self, record: ExplainabilityRun, **fields: Any) -> ExplainabilityRun:
        for key, value in fields.items():
            setattr(record, key, value)
        record.updated_at = utc_now()
        self._session.flush()
        return record

    def list_active(self) -> list[ExplainabilityRun]:
        stmt = select(ExplainabilityRun).where(
            ExplainabilityRun.status.in_(("pending", "running", "cancelling"))
        )
        return list(self._session.scalars(stmt).all())

    def mark_interrupted(self, record: ExplainabilityRun, message: str) -> ExplainabilityRun:
        return self.update_fields(
            record,
            status="interrupted",
            error_message=message,
            completed_at=utc_now(),
        )

    def list_runs(
        self,
        *,
        dataset_id: str | None = None,
        experiment_id: str | None = None,
        artifact_id: str | None = None,
        evaluation_id: str | None = None,
        status: str | None = None,
        limit: int = DEFAULT_XAI_LIST_LIMIT,
        offset: int = 0,
    ) -> tuple[list[ExplainabilityRun], int]:
        bounded_limit = max(1, min(int(limit), MAX_XAI_LIST_LIMIT))
        bounded_offset = max(0, int(offset))

        filters = []
        if dataset_id:
            filters.append(ExplainabilityRun.dataset_id == dataset_id)
        if experiment_id:
            filters.append(ExplainabilityRun.experiment_id == experiment_id)
        if artifact_id:
            filters.append(ExplainabilityRun.artifact_id == artifact_id)
        if evaluation_id:
            filters.append(ExplainabilityRun.evaluation_id == evaluation_id)
        if status:
            filters.append(ExplainabilityRun.status == status)

        count_stmt = select(func.count()).select_from(ExplainabilityRun)
        list_stmt = select(ExplainabilityRun)
        for cond in filters:
            count_stmt = count_stmt.where(cond)
            list_stmt = list_stmt.where(cond)

        total = int(self._session.scalar(count_stmt) or 0)
        list_stmt = (
            list_stmt.order_by(ExplainabilityRun.created_at.desc(), ExplainabilityRun.id.desc())
            .limit(bounded_limit)
            .offset(bounded_offset)
        )
        items = list(self._session.scalars(list_stmt).all())
        return items, total
