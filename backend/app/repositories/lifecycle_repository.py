"""SQLAlchemy repository for Milestone 12 lifecycle, versioning, registry & reproducibility tables."""

import json
from typing import Any

from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import Session

from app.models.dataset import utc_now
from app.models.lifecycle import (
    ConfigurationVersion,
    DatasetVersion,
    EntityNote,
    EntityTag,
    EnvironmentSnapshot,
    ExperimentActivityEvent,
    ModelLifecycleEvent,
    ModelVersion,
    RegisteredModel,
    ReproductionRun,
)


def _begin_immediate_if_sqlite(session: Session) -> None:
    bind = session.get_bind()
    if bind is not None and bind.dialect.name == "sqlite" and not session.in_transaction():
        session.execute(text("BEGIN IMMEDIATE"))


class SQLAlchemyLifecycleRepository:
    """Service-owned transactional repository (flushes only; never commits)."""

    def __init__(self, session: Session) -> None:
        self._session = session

    # --- Dataset Versions ---
    def next_dataset_version_number(self, dataset_id: str) -> int:
        _begin_immediate_if_sqlite(self._session)
        cur = self._session.scalar(
            select(func.max(DatasetVersion.version_number)).where(
                DatasetVersion.dataset_id == dataset_id
            )
        )
        return int(cur or 0) + 1

    def create_dataset_version(self, ver: DatasetVersion) -> DatasetVersion:
        self._session.add(ver)
        self._session.flush()
        return ver

    def get_dataset_version(self, version_id: str) -> DatasetVersion | None:
        return self._session.get(DatasetVersion, version_id)

    def list_dataset_versions(self, dataset_id: str) -> list[DatasetVersion]:
        stmt = (
            select(DatasetVersion)
            .where(DatasetVersion.dataset_id == dataset_id)
            .order_by(DatasetVersion.version_number.desc())
        )
        return list(self._session.scalars(stmt).all())

    # --- Configuration Versions ---
    def next_config_version_number(self, config_type: str, entity_id: str) -> int:
        _begin_immediate_if_sqlite(self._session)
        cur = self._session.scalar(
            select(func.max(ConfigurationVersion.version_number)).where(
                ConfigurationVersion.config_type == config_type,
                ConfigurationVersion.entity_id == entity_id,
            )
        )
        return int(cur or 0) + 1

    def create_config_version(self, ver: ConfigurationVersion) -> ConfigurationVersion:
        self._session.add(ver)
        self._session.flush()
        return ver

    def get_config_version(self, version_id: str) -> ConfigurationVersion | None:
        return self._session.get(ConfigurationVersion, version_id)

    def list_config_versions(
        self,
        *,
        experiment_id: str | None = None,
        entity_id: str | None = None,
        config_type: str | None = None,
    ) -> list[ConfigurationVersion]:
        stmt = select(ConfigurationVersion)
        if experiment_id:
            stmt = stmt.where(ConfigurationVersion.experiment_id == experiment_id)
        if entity_id:
            stmt = stmt.where(ConfigurationVersion.entity_id == entity_id)
        if config_type:
            stmt = stmt.where(ConfigurationVersion.config_type == config_type)
        stmt = stmt.order_by(
            ConfigurationVersion.created_at.desc(), ConfigurationVersion.version_number.desc()
        )
        return list(self._session.scalars(stmt).all())

    # --- Registered Models & Versions ---
    def create_registered_model(self, model: RegisteredModel) -> RegisteredModel:
        self._session.add(model)
        self._session.flush()
        return model

    def get_registered_model(self, model_id: str) -> RegisteredModel | None:
        return self._session.get(RegisteredModel, model_id)

    def get_registered_model_by_name(self, name: str) -> RegisteredModel | None:
        return self._session.scalar(
            select(RegisteredModel).where(func.lower(RegisteredModel.name) == name.strip().lower())
        )

    def list_registered_models(
        self,
        *,
        problem_type: str | None = None,
        include_archived: bool = False,
        search: str | None = None,
        tag: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[RegisteredModel], int]:
        bounded_limit = max(1, min(int(limit), 100))
        bounded_offset = max(0, int(offset))
        stmt = select(RegisteredModel)
        count_stmt = select(func.count()).select_from(RegisteredModel)

        if not include_archived:
            stmt = stmt.where(RegisteredModel.is_archived.is_(False))
            count_stmt = count_stmt.where(RegisteredModel.is_archived.is_(False))
        if problem_type:
            stmt = stmt.where(RegisteredModel.problem_type == problem_type)
            count_stmt = count_stmt.where(RegisteredModel.problem_type == problem_type)
        if search:
            pat = f"%{search.strip().lower()}%"
            cond = func.lower(RegisteredModel.name).like(pat) | func.lower(
                RegisteredModel.description
            ).like(pat)
            stmt = stmt.where(cond)
            count_stmt = count_stmt.where(cond)
        if tag:
            tagged_ids = select(EntityTag.entity_id).where(
                EntityTag.entity_type == "registered_model",
                EntityTag.tag == tag.strip().lower(),
            )
            stmt = stmt.where(RegisteredModel.id.in_(tagged_ids))
            count_stmt = count_stmt.where(RegisteredModel.id.in_(tagged_ids))

        total = int(self._session.scalar(count_stmt) or 0)
        items = list(
            self._session.scalars(
                stmt.order_by(RegisteredModel.updated_at.desc(), RegisteredModel.id.desc())
                .limit(bounded_limit)
                .offset(bounded_offset)
            ).all()
        )
        return items, total

    def next_model_version_number(self, registered_model_id: str) -> int:
        _begin_immediate_if_sqlite(self._session)
        cur = self._session.scalar(
            select(func.max(ModelVersion.version_number)).where(
                ModelVersion.registered_model_id == registered_model_id
            )
        )
        return int(cur or 0) + 1

    def create_model_version(self, mv: ModelVersion) -> ModelVersion:
        self._session.add(mv)
        self._session.flush()
        return mv

    def get_model_version(self, version_id: str) -> ModelVersion | None:
        return self._session.get(ModelVersion, version_id)

    def list_model_versions(self, registered_model_id: str) -> list[ModelVersion]:
        stmt = (
            select(ModelVersion)
            .where(ModelVersion.registered_model_id == registered_model_id)
            .order_by(ModelVersion.version_number.desc())
        )
        return list(self._session.scalars(stmt).all())

    def list_model_versions_for_artifact(self, artifact_id: str) -> list[ModelVersion]:
        stmt = select(ModelVersion).where(ModelVersion.artifact_id == artifact_id)
        return list(self._session.scalars(stmt).all())

    def add_lifecycle_event(self, ev: ModelLifecycleEvent) -> ModelLifecycleEvent:
        self._session.add(ev)
        self._session.flush()
        return ev

    def list_lifecycle_events(self, model_version_id: str) -> list[ModelLifecycleEvent]:
        stmt = (
            select(ModelLifecycleEvent)
            .where(ModelLifecycleEvent.model_version_id == model_version_id)
            .order_by(ModelLifecycleEvent.created_at.asc(), ModelLifecycleEvent.id.asc())
        )
        return list(self._session.scalars(stmt).all())

    # --- Environment Snapshots ---
    def create_env_snapshot(self, snap: EnvironmentSnapshot) -> EnvironmentSnapshot:
        self._session.add(snap)
        self._session.flush()
        return snap

    def get_env_snapshot(self, snap_id: str) -> EnvironmentSnapshot | None:
        return self._session.get(EnvironmentSnapshot, snap_id)

    def get_latest_env_snapshot(
        self, entity_type: str, entity_id: str
    ) -> EnvironmentSnapshot | None:
        stmt = (
            select(EnvironmentSnapshot)
            .where(
                EnvironmentSnapshot.entity_type == entity_type,
                EnvironmentSnapshot.entity_id == entity_id,
            )
            .order_by(EnvironmentSnapshot.created_at.desc())
            .limit(1)
        )
        return self._session.scalar(stmt)

    # --- Reproduction Runs ---
    def create_reproduction(self, rec: ReproductionRun) -> ReproductionRun:
        self._session.add(rec)
        self._session.flush()
        return rec

    def get_reproduction(self, repro_id: str) -> ReproductionRun | None:
        return self._session.get(ReproductionRun, repro_id)

    def list_reproductions(
        self,
        *,
        experiment_id: str | None = None,
        reference_run_id: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[ReproductionRun], int]:
        bounded_limit = max(1, min(int(limit), 100))
        bounded_offset = max(0, int(offset))
        stmt = select(ReproductionRun)
        count_stmt = select(func.count()).select_from(ReproductionRun)
        if experiment_id:
            stmt = stmt.where(ReproductionRun.reference_experiment_id == experiment_id)
            count_stmt = count_stmt.where(ReproductionRun.reference_experiment_id == experiment_id)
        if reference_run_id:
            stmt = stmt.where(ReproductionRun.reference_run_id == reference_run_id)
            count_stmt = count_stmt.where(ReproductionRun.reference_run_id == reference_run_id)
        total = int(self._session.scalar(count_stmt) or 0)
        items = list(
            self._session.scalars(
                stmt.order_by(ReproductionRun.created_at.desc(), ReproductionRun.id.desc())
                .limit(bounded_limit)
                .offset(bounded_offset)
            ).all()
        )
        return items, total

    # --- Tags & Notes ---
    def add_tag(self, entity_type: str, entity_id: str, tag: str) -> EntityTag:
        existing = self._session.scalar(
            select(EntityTag).where(
                EntityTag.entity_type == entity_type,
                EntityTag.entity_id == entity_id,
                EntityTag.tag == tag,
            )
        )
        if existing is not None:
            return existing
        rec = EntityTag(entity_type=entity_type, entity_id=entity_id, tag=tag)
        self._session.add(rec)
        self._session.flush()
        return rec

    def remove_tag(self, entity_type: str, entity_id: str, tag: str) -> bool:
        res = self._session.execute(
            delete(EntityTag).where(
                EntityTag.entity_type == entity_type,
                EntityTag.entity_id == entity_id,
                EntityTag.tag == tag,
            )
        )
        self._session.flush()
        return int(res.rowcount or 0) > 0

    def list_tags(self, entity_type: str, entity_id: str) -> list[str]:
        stmt = (
            select(EntityTag.tag)
            .where(EntityTag.entity_type == entity_type, EntityTag.entity_id == entity_id)
            .order_by(EntityTag.tag.asc())
        )
        return list(self._session.scalars(stmt).all())

    def create_note(self, note: EntityNote) -> EntityNote:
        self._session.add(note)
        self._session.flush()
        return note

    def get_note(self, note_id: str) -> EntityNote | None:
        return self._session.get(EntityNote, note_id)

    def list_notes(self, entity_type: str, entity_id: str) -> list[EntityNote]:
        stmt = (
            select(EntityNote)
            .where(EntityNote.entity_type == entity_type, EntityNote.entity_id == entity_id)
            .order_by(EntityNote.updated_at.desc(), EntityNote.id.desc())
        )
        return list(self._session.scalars(stmt).all())

    def delete_note(self, note_id: str) -> bool:
        rec = self.get_note(note_id)
        if rec is None:
            return False
        self._session.delete(rec)
        self._session.flush()
        return True

    # --- Experiment Activity Events ---
    def add_activity_event(
        self,
        *,
        experiment_id: str,
        event_type: str,
        summary: str,
        actor_type: str = "user",
        related_entity_type: str | None = None,
        related_entity_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> ExperimentActivityEvent:
        ev = ExperimentActivityEvent(
            experiment_id=experiment_id,
            event_type=event_type[:64],
            actor_type=actor_type if actor_type in ("user", "system") else "user",
            related_entity_type=related_entity_type,
            related_entity_id=related_entity_id,
            summary=summary[:500],
            details_json=json.dumps(details or {}, allow_nan=False),
            created_at=utc_now(),
        )
        self._session.add(ev)
        self._session.flush()
        return ev

    def list_activity_events(
        self, experiment_id: str, *, limit: int = 100, offset: int = 0
    ) -> tuple[list[ExperimentActivityEvent], int]:
        bounded_limit = max(1, min(int(limit), 200))
        bounded_offset = max(0, int(offset))
        total = int(
            self._session.scalar(
                select(func.count())
                .select_from(ExperimentActivityEvent)
                .where(ExperimentActivityEvent.experiment_id == experiment_id)
            )
            or 0
        )
        items = list(
            self._session.scalars(
                select(ExperimentActivityEvent)
                .where(ExperimentActivityEvent.experiment_id == experiment_id)
                .order_by(
                    ExperimentActivityEvent.created_at.desc(), ExperimentActivityEvent.id.desc()
                )
                .limit(bounded_limit)
                .offset(bounded_offset)
            ).all()
        )
        return items, total
