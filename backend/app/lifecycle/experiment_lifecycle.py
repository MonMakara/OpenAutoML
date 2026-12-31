"""Experiment lifecycle management: archive, restore, pin, rename, search & filter (AML-120)."""

from typing import Any

from sqlalchemy import func, select

from app.core.database import DatabaseManager
from app.lifecycle.exceptions import LifecycleError, LifecycleNotFoundError
from app.models.dataset import utc_now
from app.models.evaluation import ModelEvaluation
from app.models.experiment import Experiment
from app.models.explainability import ExplainabilityRun
from app.models.lifecycle import EntityTag, ModelVersion
from app.models.optimization import OptimizationRun
from app.models.training import TrainingRun
from app.repositories.lifecycle_repository import SQLAlchemyLifecycleRepository

MAX_EXPERIMENT_NAME_LEN = 120
MAX_DESCRIPTION_LEN = 2000
MAX_NOTES_LEN = 10_000


class ExperimentLifecycleService:
    """Extends Experiment records with archival, pinning, notes, search & multi-run counts."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    def _get_or_404(self, session: Any, experiment_id: str) -> Experiment:
        exp = session.get(Experiment, experiment_id)
        if exp is None:
            raise LifecycleNotFoundError(f"Experiment '{experiment_id}' not found.")
        return exp

    def _summarize(self, session: Any, exp: Experiment) -> dict[str, Any]:
        repo = SQLAlchemyLifecycleRepository(session)
        tags = repo.list_tags("experiment", exp.id)
        train_cnt = int(
            session.scalar(
                select(func.count())
                .select_from(TrainingRun)
                .where(TrainingRun.experiment_id == exp.id)
            )
            or 0
        )
        opt_cnt = int(
            session.scalar(
                select(func.count())
                .select_from(OptimizationRun)
                .where(OptimizationRun.experiment_id == exp.id)
            )
            or 0
        )
        eval_cnt = int(
            session.scalar(
                select(func.count())
                .select_from(ModelEvaluation)
                .where(ModelEvaluation.experiment_id == exp.id)
            )
            or 0
        )
        xai_cnt = int(
            session.scalar(
                select(func.count())
                .select_from(ExplainabilityRun)
                .where(ExplainabilityRun.experiment_id == exp.id)
            )
            or 0
        )
        mv_cnt = int(
            session.scalar(
                select(func.count())
                .select_from(ModelVersion)
                .where(ModelVersion.experiment_id == exp.id)
            )
            or 0
        )
        return {
            "id": exp.id,
            "name": exp.name,
            "description": exp.description,
            "notes": exp.notes,
            "dataset_id": exp.dataset_id,
            "dataset_version_id": exp.dataset_version_id,
            "dataset_checksum": exp.dataset_checksum,
            "target_column": exp.target_column,
            "problem_type": exp.problem_type,
            "status": exp.status,
            "version": exp.version,
            "latest_split_id": exp.latest_split_id,
            "is_archived": bool(exp.is_archived),
            "archived_at": exp.archived_at.isoformat() if exp.archived_at else None,
            "is_pinned": bool(exp.is_pinned),
            "tags": tags,
            "counts": {
                "training_runs": train_cnt,
                "optimization_runs": opt_cnt,
                "evaluations": eval_cnt,
                "explainability_runs": xai_cnt,
                "registered_model_versions": mv_cnt,
            },
            "created_at": exp.created_at.isoformat(),
            "updated_at": exp.updated_at.isoformat(),
        }

    def get_experiment_overview(self, experiment_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            exp = self._get_or_404(session, experiment_id)
            return self._summarize(session, exp)

    def archive_experiment(self, experiment_id: str, *, reason: str = "") -> dict[str, Any]:
        with self._db.session_scope() as session:
            exp = self._get_or_404(session, experiment_id)
            if not exp.is_archived:
                exp.is_archived = True
                exp.archived_at = utc_now()
                exp.is_pinned = False
                exp.updated_at = utc_now()
                SQLAlchemyLifecycleRepository(session).add_activity_event(
                    experiment_id=exp.id,
                    event_type="experiment_archived",
                    actor_type="user",
                    related_entity_type="experiment",
                    related_entity_id=exp.id,
                    summary=f"Archived experiment '{exp.name}'."
                    + (f" Reason: {reason.strip()[:200]}" if reason.strip() else ""),
                )
            return self._summarize(session, exp)

    def restore_experiment(self, experiment_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            exp = self._get_or_404(session, experiment_id)
            if exp.is_archived:
                exp.is_archived = False
                exp.archived_at = None
                exp.updated_at = utc_now()
                SQLAlchemyLifecycleRepository(session).add_activity_event(
                    experiment_id=exp.id,
                    event_type="experiment_restored",
                    actor_type="user",
                    related_entity_type="experiment",
                    related_entity_id=exp.id,
                    summary=f"Restored archived experiment '{exp.name}'.",
                )
            return self._summarize(session, exp)

    def set_pinned(self, experiment_id: str, *, pinned: bool) -> dict[str, Any]:
        with self._db.session_scope() as session:
            exp = self._get_or_404(session, experiment_id)
            if pinned and exp.is_archived:
                raise LifecycleError("Cannot pin an archived experiment; restore it first.")
            exp.is_pinned = bool(pinned)
            exp.updated_at = utc_now()
            return self._summarize(session, exp)

    def update_metadata(
        self,
        experiment_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Update editable experiment metadata without mutating historical snapshots or runs."""
        with self._db.session_scope() as session:
            exp = self._get_or_404(session, experiment_id)
            if name is not None:
                cleaned = " ".join(name.strip().split())
                if not cleaned or len(cleaned) > MAX_EXPERIMENT_NAME_LEN:
                    raise LifecycleError(
                        f"Experiment name must be 1..{MAX_EXPERIMENT_NAME_LEN} characters."
                    )
                exp.name = cleaned
            if description is not None:
                if len(description) > MAX_DESCRIPTION_LEN:
                    raise LifecycleError(
                        f"Experiment description cannot exceed {MAX_DESCRIPTION_LEN} characters."
                    )
                exp.description = description.strip()
            if notes is not None:
                if len(notes) > MAX_NOTES_LEN:
                    raise LifecycleError(
                        f"Experiment notes cannot exceed {MAX_NOTES_LEN} characters."
                    )
                exp.notes = notes
            exp.updated_at = utc_now()
            SQLAlchemyLifecycleRepository(session).add_activity_event(
                experiment_id=exp.id,
                event_type="experiment_metadata_updated",
                actor_type="user",
                related_entity_type="experiment",
                related_entity_id=exp.id,
                summary=f"Updated metadata for experiment '{exp.name}'.",
            )
            return self._summarize(session, exp)

    def search_experiments(
        self,
        *,
        dataset_id: str | None = None,
        problem_type: str | None = None,
        status: str | None = None,
        include_archived: bool = False,
        pinned_only: bool = False,
        search: str | None = None,
        tag: str | None = None,
        sort_by: str = "updated_at",
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        bounded_limit = max(1, min(int(limit), 100))
        bounded_offset = max(0, int(offset))
        with self._db.session_scope() as session:
            stmt = select(Experiment)
            count_stmt = select(func.count()).select_from(Experiment)

            if not include_archived:
                stmt = stmt.where(Experiment.is_archived.is_(False))
                count_stmt = count_stmt.where(Experiment.is_archived.is_(False))
            if pinned_only:
                stmt = stmt.where(Experiment.is_pinned.is_(True))
                count_stmt = count_stmt.where(Experiment.is_pinned.is_(True))
            if dataset_id:
                stmt = stmt.where(Experiment.dataset_id == dataset_id)
                count_stmt = count_stmt.where(Experiment.dataset_id == dataset_id)
            if problem_type:
                stmt = stmt.where(Experiment.problem_type == problem_type)
                count_stmt = count_stmt.where(Experiment.problem_type == problem_type)
            if status:
                stmt = stmt.where(Experiment.status == status)
                count_stmt = count_stmt.where(Experiment.status == status)
            if search and search.strip():
                pat = f"%{search.strip().lower()}%"
                cond = (
                    func.lower(Experiment.name).like(pat)
                    | func.lower(Experiment.description).like(pat)
                    | func.lower(Experiment.target_column).like(pat)
                )
                stmt = stmt.where(cond)
                count_stmt = count_stmt.where(cond)
            if tag and tag.strip():
                tagged = select(EntityTag.entity_id).where(
                    EntityTag.entity_type == "experiment",
                    EntityTag.tag == tag.strip().lower(),
                )
                stmt = stmt.where(Experiment.id.in_(tagged))
                count_stmt = count_stmt.where(Experiment.id.in_(tagged))

            if sort_by == "name":
                order = (Experiment.is_pinned.desc(), func.lower(Experiment.name).asc())
            elif sort_by == "created_at":
                order = (Experiment.is_pinned.desc(), Experiment.created_at.desc())
            else:
                order = (Experiment.is_pinned.desc(), Experiment.updated_at.desc())

            total = int(session.scalar(count_stmt) or 0)
            rows = list(
                session.scalars(
                    stmt.order_by(*order).limit(bounded_limit).offset(bounded_offset)
                ).all()
            )
            return {
                "items": [self._summarize(session, r) for r in rows],
                "total": total,
                "limit": bounded_limit,
                "offset": bounded_offset,
            }
