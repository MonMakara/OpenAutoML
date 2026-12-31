"""Reference-aware deletion and archival lifecycle management (Milestone 12)."""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.database import DatabaseManager
from app.core.storage import StorageError, StorageService
from app.lifecycle.exceptions import ArtifactReferenceError, LifecycleNotFoundError
from app.models.dataset import Dataset
from app.models.evaluation import ModelEvaluation
from app.models.experiment import DatasetSplit, Experiment
from app.models.job import BackgroundJob
from app.models.lifecycle import DatasetVersion, ModelVersion
from app.models.optimization import OptimizationArtifact
from app.models.training import TrainingArtifact

ACTIVE_JOB_STATUSES = ("pending", "queued", "blocked", "running", "cancelling")
VALID_DEPENDENCY_ENTITY_TYPES = frozenset(
    {
        "dataset",
        "dataset_version",
        "experiment",
        "training_artifact",
        "optimization_artifact",
    }
)


class ReferenceLifecycleService:
    """Inspects cross-entity dependencies and guards destructive artifact/version deletions."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        storage_service: StorageService,
    ) -> None:
        self._db = db_manager
        self._storage = storage_service

    def inspect_dependencies(self, entity_type: str, entity_id: str) -> dict[str, Any]:
        """Inspect active jobs, registered models, experiments, splits & immutable evaluations."""
        with self._db.session_scope() as session:
            return self._inspect_with_session(session, entity_type, entity_id)

    def _inspect_with_session(
        self, session: Session, entity_type: str, entity_id: str
    ) -> dict[str, Any]:
        if entity_type not in VALID_DEPENDENCY_ENTITY_TYPES:
            raise ArtifactReferenceError(
                f"Unsupported entity_type '{entity_type}'. "
                f"Expected one of {sorted(VALID_DEPENDENCY_ENTITY_TYPES)}."
            )

        active_jobs: list[dict[str, Any]] = []
        active_model_versions: list[dict[str, Any]] = []
        archived_model_versions: list[dict[str, Any]] = []
        experiments: list[dict[str, Any]] = []
        splits: list[dict[str, Any]] = []
        immutable_evaluations: list[dict[str, Any]] = []
        blocking_reasons: list[str] = []

        if entity_type == "dataset":
            dataset = session.get(Dataset, entity_id)
            if dataset is None:
                raise LifecycleNotFoundError(f"Dataset '{entity_id}' was not found.")
            active_jobs = self._active_jobs_for(session, dataset_id=entity_id)
            exps = list(
                session.scalars(select(Experiment).where(Experiment.dataset_id == entity_id))
            )
            experiments = [
                {"experiment_id": e.id, "name": e.name, "is_archived": bool(e.is_archived)}
                for e in exps
            ]
            split_rows = list(
                session.scalars(select(DatasetSplit).where(DatasetSplit.dataset_id == entity_id))
            )
            splits = [{"split_id": s.id, "experiment_id": s.experiment_id} for s in split_rows]
            eval_rows = list(
                session.scalars(
                    select(ModelEvaluation).where(
                        ModelEvaluation.dataset_id == entity_id,
                        ModelEvaluation.is_immutable.is_(True),
                    )
                )
            )
            immutable_evaluations = [
                {
                    "evaluation_id": ev.id,
                    "evaluation_source": ev.evaluation_source,
                    "status": ev.status,
                }
                for ev in eval_rows
            ]
            mvs = list(
                session.scalars(select(ModelVersion).where(ModelVersion.dataset_id == entity_id))
            )
            active_model_versions, archived_model_versions = self._partition_model_versions(mvs)

        elif entity_type == "dataset_version":
            version = session.get(DatasetVersion, entity_id)
            if version is None:
                raise LifecycleNotFoundError(f"Dataset version '{entity_id}' was not found.")
            active_jobs = self._active_jobs_for(session, dataset_id=version.dataset_id)
            exps = list(
                session.scalars(
                    select(Experiment).where(Experiment.dataset_version_id == version.id)
                )
            )
            experiments = [
                {"experiment_id": e.id, "name": e.name, "is_archived": bool(e.is_archived)}
                for e in exps
            ]
            split_rows = list(
                session.scalars(
                    select(DatasetSplit).where(
                        DatasetSplit.dataset_id == version.dataset_id,
                        DatasetSplit.dataset_checksum == version.sha256_checksum,
                    )
                )
            )
            splits = [{"split_id": s.id, "experiment_id": s.experiment_id} for s in split_rows]
            eval_rows = list(
                session.scalars(
                    select(ModelEvaluation).where(
                        ModelEvaluation.dataset_id == version.dataset_id,
                        ModelEvaluation.dataset_checksum == version.sha256_checksum,
                        ModelEvaluation.is_immutable.is_(True),
                    )
                )
            )
            immutable_evaluations = [
                {
                    "evaluation_id": ev.id,
                    "evaluation_source": ev.evaluation_source,
                    "status": ev.status,
                }
                for ev in eval_rows
            ]
            mvs = list(
                session.scalars(
                    select(ModelVersion).where(
                        (ModelVersion.dataset_version_id == version.id)
                        | (
                            (ModelVersion.dataset_id == version.dataset_id)
                            & (ModelVersion.dataset_checksum == version.sha256_checksum)
                        )
                    )
                )
            )
            active_model_versions, archived_model_versions = self._partition_model_versions(mvs)

        elif entity_type == "experiment":
            experiment = session.get(Experiment, entity_id)
            if experiment is None:
                raise LifecycleNotFoundError(f"Experiment '{entity_id}' was not found.")
            active_jobs = self._active_jobs_for(session, experiment_id=entity_id)
            split_rows = list(
                session.scalars(select(DatasetSplit).where(DatasetSplit.experiment_id == entity_id))
            )
            splits = [{"split_id": s.id, "experiment_id": s.experiment_id} for s in split_rows]
            eval_rows = list(
                session.scalars(
                    select(ModelEvaluation).where(
                        ModelEvaluation.experiment_id == entity_id,
                        ModelEvaluation.is_immutable.is_(True),
                    )
                )
            )
            immutable_evaluations = [
                {
                    "evaluation_id": ev.id,
                    "evaluation_source": ev.evaluation_source,
                    "status": ev.status,
                }
                for ev in eval_rows
            ]
            mvs = list(
                session.scalars(select(ModelVersion).where(ModelVersion.experiment_id == entity_id))
            )
            active_model_versions, archived_model_versions = self._partition_model_versions(mvs)

        elif entity_type in ("training_artifact", "optimization_artifact"):
            source = "training" if entity_type == "training_artifact" else "optimization"
            artifact = (
                session.get(TrainingArtifact, entity_id)
                if source == "training"
                else session.get(OptimizationArtifact, entity_id)
            )
            if artifact is None:
                raise LifecycleNotFoundError(f"{entity_type} '{entity_id}' was not found.")
            active_jobs = self._active_jobs_for(session, experiment_id=artifact.experiment_id)
            eval_rows = list(
                session.scalars(
                    select(ModelEvaluation).where(
                        ModelEvaluation.artifact_id == entity_id,
                        ModelEvaluation.artifact_source == source,
                        ModelEvaluation.is_immutable.is_(True),
                    )
                )
            )
            immutable_evaluations = [
                {
                    "evaluation_id": ev.id,
                    "evaluation_source": ev.evaluation_source,
                    "status": ev.status,
                }
                for ev in eval_rows
            ]
            mvs = list(
                session.scalars(
                    select(ModelVersion).where(
                        ModelVersion.artifact_id == entity_id,
                        ModelVersion.artifact_source == source,
                    )
                )
            )
            active_model_versions, archived_model_versions = self._partition_model_versions(mvs)

        if active_jobs:
            blocking_reasons.append(
                f"{len(active_jobs)} active background job(s) currently reference this entity."
            )
        if active_model_versions:
            blocking_reasons.append(
                f"{len(active_model_versions)} non-archived registered model version(s) "
                "depend on this entity. Archive those model versions first."
            )
        active_exps = [e for e in experiments if not e["is_archived"]]
        if active_exps:
            blocking_reasons.append(
                f"{len(active_exps)} active experiment(s) reference this entity."
            )
        if immutable_evaluations:
            blocking_reasons.append(
                f"{len(immutable_evaluations)} immutable evaluation audit record(s) "
                "reference this entity."
            )

        return {
            "entity_type": entity_type,
            "entity_id": entity_id,
            "active_jobs": active_jobs,
            "active_model_versions": active_model_versions,
            "archived_model_versions": archived_model_versions,
            "experiments": experiments,
            "splits": splits,
            "immutable_evaluations": immutable_evaluations,
            "can_safely_delete": len(blocking_reasons) == 0,
            "blocking_reasons": blocking_reasons,
        }

    def safe_delete_dataset_version(
        self,
        dataset_id: str,
        version_id: str,
        *,
        force: bool = False,
    ) -> dict[str, Any]:
        """Mark a dataset version missing & remove its unshared stored file if unblocked."""
        with self._db.session_scope() as session:
            version = session.get(DatasetVersion, version_id)
            if version is None or version.dataset_id != dataset_id:
                raise LifecycleNotFoundError(
                    f"Dataset version '{version_id}' was not found for dataset '{dataset_id}'."
                )

            deps = self._inspect_with_session(session, "dataset_version", version_id)
            if deps["active_jobs"]:
                raise ArtifactReferenceError(
                    "Cannot delete dataset version while active background jobs "
                    "reference this dataset."
                )
            if deps["active_model_versions"]:
                raise ArtifactReferenceError(
                    "Cannot delete dataset version referenced by non-archived registered model "
                    "versions. Archive those model versions first."
                )
            if not force and not deps["can_safely_delete"]:
                raise ArtifactReferenceError(
                    "Dataset version has active references: " + " ".join(deps["blocking_reasons"])
                )

            other_active_refs = session.scalar(
                select(func.count())
                .select_from(DatasetVersion)
                .where(
                    DatasetVersion.storage_key == version.storage_key,
                    DatasetVersion.id != version.id,
                    DatasetVersion.status == "active",
                )
            )
            parent_dataset = session.get(Dataset, dataset_id)
            parent_uses_same_key = (
                parent_dataset is not None and parent_dataset.storage_key == version.storage_key
            )
            file_deleted = False
            if (other_active_refs or 0) == 0 and not parent_uses_same_key:
                try:
                    file_deleted = self._storage.delete_file("datasets", version.storage_key)
                except StorageError:
                    file_deleted = False

            version.status = "missing"
            session.commit()

            return {
                "dataset_id": dataset_id,
                "version_id": version.id,
                "version_number": version.version_number,
                "status": version.status,
                "stored_file_deleted": file_deleted,
                "immutable_evaluations_preserved": len(deps["immutable_evaluations"]),
                "note": (
                    "Version metadata retained with status='missing' so historical records "
                    "remain auditable and never falsely report exact reproducibility."
                ),
            }

    def safe_delete_artifact(
        self,
        artifact_source: str,
        artifact_id: str,
        *,
        force: bool = False,
    ) -> dict[str, Any]:
        """Safely delete a model artifact only when unreferenced by active jobs or models."""
        if artifact_source not in ("training", "optimization"):
            raise ArtifactReferenceError(
                f"Invalid artifact_source '{artifact_source}'. "
                "Expected 'training' or 'optimization'."
            )
        entity_type = (
            "training_artifact" if artifact_source == "training" else "optimization_artifact"
        )
        with self._db.session_scope() as session:
            artifact = (
                session.get(TrainingArtifact, artifact_id)
                if artifact_source == "training"
                else session.get(OptimizationArtifact, artifact_id)
            )
            if artifact is None:
                raise LifecycleNotFoundError(f"{entity_type} '{artifact_id}' was not found.")

            deps = self._inspect_with_session(session, entity_type, artifact_id)
            if deps["active_jobs"]:
                raise ArtifactReferenceError(
                    "Cannot delete artifact while active background jobs reference its experiment."
                )
            if deps["active_model_versions"]:
                raise ArtifactReferenceError(
                    "Cannot delete artifact referenced by non-archived registered model "
                    "version(s). Archive all referencing model versions first."
                )
            if not force and deps["immutable_evaluations"]:
                raise ArtifactReferenceError(
                    "Artifact is referenced by immutable evaluation audit record(s). "
                    "Pass force=True to remove only the binary while preserving evaluation history."
                )

            file_deleted = False
            try:
                file_deleted = self._storage.delete_file("models", artifact.storage_key)
            except StorageError:
                file_deleted = False

            if not deps["archived_model_versions"] and not deps["immutable_evaluations"]:
                session.delete(artifact)
                record_deleted = True
            else:
                record_deleted = False
            session.commit()

            return {
                "artifact_source": artifact_source,
                "artifact_id": artifact_id,
                "stored_file_deleted": file_deleted,
                "artifact_record_deleted": record_deleted,
                "immutable_evaluations_preserved": len(deps["immutable_evaluations"]),
            }

    @staticmethod
    def _active_jobs_for(
        session: Session,
        *,
        dataset_id: str | None = None,
        experiment_id: str | None = None,
    ) -> list[dict[str, Any]]:
        stmt = select(BackgroundJob).where(BackgroundJob.status.in_(ACTIVE_JOB_STATUSES))
        if dataset_id is not None:
            stmt = stmt.where(BackgroundJob.dataset_id == dataset_id)
        if experiment_id is not None:
            stmt = stmt.where(BackgroundJob.experiment_id == experiment_id)
        jobs = list(session.scalars(stmt))
        return [
            {
                "job_id": j.id,
                "job_type": j.job_type,
                "status": j.status,
                "display_name": j.display_name,
            }
            for j in jobs
        ]

    @staticmethod
    def _partition_model_versions(
        versions: list[ModelVersion],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        active: list[dict[str, Any]] = []
        archived: list[dict[str, Any]] = []
        for mv in versions:
            item = {
                "model_version_id": mv.id,
                "registered_model_id": mv.registered_model_id,
                "version_number": mv.version_number,
                "lifecycle_state": mv.lifecycle_state,
            }
            if mv.lifecycle_state == "archived":
                archived.append(item)
            else:
                active.append(item)
        return active, archived
