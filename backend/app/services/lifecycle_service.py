"""Application service facade bridging FastAPI lifecycle routes to pure app.lifecycle domain."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, BinaryIO, TypeVar

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.storage import StorageError, StorageService
from app.lifecycle.config_versions import ConfigurationVersionService
from app.lifecycle.dataset_comparison import DatasetVersionComparisonService
from app.lifecycle.dataset_versions import DatasetVersionService
from app.lifecycle.exceptions import (
    ArtifactReferenceError,
    DatasetVersionError,
    ImportValidationError,
    LifecycleError,
    LifecycleNotFoundError,
    LineageError,
    ModelRegistryError,
    ReproductionError,
)
from app.lifecycle.experiment_lifecycle import ExperimentLifecycleService
from app.lifecycle.exporter import ExperimentExportService
from app.lifecycle.historical_comparison import HistoricalComparisonService
from app.lifecycle.importer import ExperimentImportService
from app.lifecycle.lineage import ArtifactLineageService
from app.lifecycle.model_cards import ModelCardService
from app.lifecycle.model_registry import ModelRegistryService
from app.lifecycle.organization import OrganizationService
from app.lifecycle.reference_lifecycle import ReferenceLifecycleService
from app.lifecycle.reproduction_engine import ExperimentReproductionService
from app.lifecycle.reproduction_verification import ReproductionVerificationService
from app.lifecycle.timeline import ExperimentTimelineService
from app.services.exceptions import ServiceError
from app.services.optimization_executor import OptimizationJobManager
from app.services.training_executor import TrainingJobManager

_T = TypeVar("_T")


def _translate(fn: Callable[[], _T]) -> _T:
    """Execute a pure lifecycle domain call and translate domain exceptions to ServiceError."""
    try:
        return fn()
    except LifecycleNotFoundError as exc:
        raise ServiceError(str(exc), code="LIFECYCLE_NOT_FOUND", status_code=404) from exc
    except ArtifactReferenceError as exc:
        raise ServiceError(str(exc), code="ARTIFACT_REFERENCE_CONFLICT", status_code=409) from exc
    except ImportValidationError as exc:
        raise ServiceError(str(exc), code="IMPORT_VALIDATION_ERROR", status_code=422) from exc
    except DatasetVersionError as exc:
        raise ServiceError(str(exc), code="DATASET_VERSION_ERROR", status_code=400) from exc
    except ModelRegistryError as exc:
        raise ServiceError(str(exc), code="MODEL_REGISTRY_ERROR", status_code=400) from exc
    except LineageError as exc:
        raise ServiceError(str(exc), code="LINEAGE_ERROR", status_code=400) from exc
    except ReproductionError as exc:
        raise ServiceError(str(exc), code="REPRODUCTION_ERROR", status_code=400) from exc
    except LifecycleError as exc:
        raise ServiceError(str(exc), code="LIFECYCLE_ERROR", status_code=400) from exc
    except StorageError as exc:
        raise ServiceError(str(exc), code="STORAGE_ERROR", status_code=400) from exc


class LifecycleApplicationService:
    """Unified facade over Milestone 12 pure domain services."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        storage_service: StorageService,
        settings: Settings,
        training_executor: TrainingJobManager,
        optimization_executor: OptimizationJobManager,
    ) -> None:
        self._db = db_manager
        self._storage = storage_service
        self._settings = settings
        self._experiments = ExperimentLifecycleService(db_manager=db_manager)
        self._dataset_versions = DatasetVersionService(
            db_manager=db_manager, storage_service=storage_service, settings=settings
        )
        self._dataset_cmp = DatasetVersionComparisonService(db_manager=db_manager)
        self._config_versions = ConfigurationVersionService(db_manager=db_manager)
        self._timeline = ExperimentTimelineService(db_manager=db_manager)
        self._organization = OrganizationService(db_manager=db_manager)
        self._registry = ModelRegistryService(
            db_manager=db_manager, storage_service=storage_service
        )
        self._cards = ModelCardService(db_manager=db_manager)
        self._lineage = ArtifactLineageService(db_manager=db_manager)
        self._comparison = HistoricalComparisonService(db_manager=db_manager)
        self._exporter = ExperimentExportService(db_manager=db_manager)
        self._importer = ExperimentImportService(db_manager=db_manager)
        self._references = ReferenceLifecycleService(
            db_manager=db_manager, storage_service=storage_service
        )
        self._repro_verify = ReproductionVerificationService(db_manager=db_manager)
        self._reproduction = ExperimentReproductionService(
            db_manager=db_manager,
            storage_service=storage_service,
            training_executor=training_executor,
            optimization_executor=optimization_executor,
        )

    # --- Dataset versions ---
    def list_dataset_versions(self, dataset_id: str) -> list[dict[str, Any]]:
        return _translate(lambda: self._dataset_versions.list_versions(dataset_id))

    def upload_dataset_version(
        self,
        dataset_id: str,
        *,
        stream: BinaryIO,
        original_filename: str,
        description: str = "",
        display_name: str | None = None,
        activate: bool = False,
    ) -> dict[str, Any]:
        return _translate(
            lambda: self._dataset_versions.upload_new_version(
                dataset_id,
                stream=stream,
                original_filename=original_filename,
                description=description,
                display_name=display_name,
                activate=activate,
            )
        )

    def get_dataset_version(self, dataset_id: str, version_id: str) -> dict[str, Any]:
        return _translate(lambda: self._dataset_versions.get_version(dataset_id, version_id))

    def restore_dataset_version(self, dataset_id: str, version_id: str) -> dict[str, Any]:
        return _translate(
            lambda: self._dataset_versions.restore_version_access(dataset_id, version_id)
        )

    def compare_dataset_versions(
        self, dataset_id: str, base_version_id: str, target_version_id: str
    ) -> dict[str, Any]:
        return _translate(
            lambda: self._dataset_cmp.compare_versions(
                dataset_id, base_version_id, target_version_id
            )
        )

    def delete_dataset_version(
        self, dataset_id: str, version_id: str, *, force: bool = False
    ) -> dict[str, Any]:
        return _translate(
            lambda: self._references.safe_delete_dataset_version(
                dataset_id, version_id, force=force
            )
        )

    def inspect_dependencies(self, entity_type: str, entity_id: str) -> dict[str, Any]:
        return _translate(lambda: self._references.inspect_dependencies(entity_type, entity_id))

    def delete_artifact(
        self, artifact_source: str, artifact_id: str, *, force: bool = False
    ) -> dict[str, Any]:
        return _translate(
            lambda: self._references.safe_delete_artifact(artifact_source, artifact_id, force=force)
        )

    # --- Experiments ---
    def search_experiments(self, **kwargs: Any) -> dict[str, Any]:
        return _translate(lambda: self._experiments.search_experiments(**kwargs))

    def get_experiment_overview(self, experiment_id: str) -> dict[str, Any]:
        return _translate(lambda: self._experiments.get_experiment_overview(experiment_id))

    def archive_experiment(self, experiment_id: str, *, reason: str = "") -> dict[str, Any]:
        return _translate(
            lambda: self._experiments.archive_experiment(experiment_id, reason=reason)
        )

    def restore_experiment(self, experiment_id: str) -> dict[str, Any]:
        return _translate(lambda: self._experiments.restore_experiment(experiment_id))

    def update_experiment_metadata(
        self,
        experiment_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        notes: str | None = None,
        is_pinned: bool | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            result = self._experiments.get_experiment_overview(experiment_id)
            if name is not None or description is not None or notes is not None:
                result = self._experiments.update_metadata(
                    experiment_id, name=name, description=description, notes=notes
                )
            if is_pinned is not None:
                result = self._experiments.set_pinned(experiment_id, pinned=is_pinned)
            return result

        return _translate(_op)

    def bind_dataset_version(self, experiment_id: str, version_id: str) -> dict[str, Any]:
        return _translate(
            lambda: self._dataset_versions.select_version_for_experiment(experiment_id, version_id)
        )

    def get_experiment_timeline(
        self,
        experiment_id: str,
        *,
        actor_type: str | None = None,
        event_type: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        return _translate(
            lambda: self._timeline.get_timeline(
                experiment_id,
                actor_type=actor_type,
                event_type=event_type,
                limit=limit,
                offset=offset,
            )
        )

    def list_experiment_config_versions(self, experiment_id: str) -> list[dict[str, Any]]:
        return _translate(lambda: self._config_versions.list_experiment_versions(experiment_id))

    def compare_config_versions(
        self, base_version_id: str, target_version_id: str
    ) -> dict[str, Any]:
        return _translate(
            lambda: self._config_versions.compare_versions(base_version_id, target_version_id)
        )

    def get_experiment_lineage(self, experiment_id: str, *, max_nodes: int = 120) -> dict[str, Any]:
        return _translate(
            lambda: self._lineage.get_experiment_lineage(experiment_id, max_nodes=max_nodes)
        )

    def compare_historical_entries(
        self,
        *,
        training_run_ids: list[str],
        optimization_run_ids: list[str],
        model_version_ids: list[str],
    ) -> dict[str, Any]:
        return _translate(
            lambda: self._comparison.compare_historical_entries(
                training_run_ids=training_run_ids,
                optimization_run_ids=optimization_run_ids,
                model_version_ids=model_version_ids,
            )
        )

    def export_experiment(
        self,
        experiment_id: str,
        *,
        export_format: str,
        run_type: str | None = None,
        run_id: str | None = None,
    ) -> tuple[bytes, str, str]:
        return _translate(
            lambda: self._exporter.export_experiment(
                experiment_id, export_format=export_format, run_type=run_type, run_id=run_id
            )
        )

    def import_experiment(
        self,
        *,
        raw_bytes: bytes,
        target_dataset_id: str | None,
        confirmed_review: bool,
        name_override: str | None,
        filename: str,
    ) -> dict[str, Any]:
        if confirmed_review:
            if not target_dataset_id:
                raise ServiceError(
                    "target_dataset_id is required to create an experiment from an import.",
                    code="IMPORT_VALIDATION_ERROR",
                    status_code=422,
                )
            return _translate(
                lambda: self._importer.create_experiment_from_import(
                    raw_bytes,
                    target_dataset_id=target_dataset_id,
                    confirmed_review=True,
                    name_override=name_override,
                    filename=filename,
                )
            )
        return _translate(
            lambda: self._importer.validate_and_preview_import(
                raw_bytes, target_dataset_id=target_dataset_id, filename=filename
            )
        )

    # --- Tags & Notes ---
    def list_tags(self, entity_type: str, entity_id: str) -> list[str]:
        return _translate(lambda: self._organization.list_tags(entity_type, entity_id))

    def add_tag(self, entity_type: str, entity_id: str, raw_tag: str) -> list[str]:
        return _translate(lambda: self._organization.add_tag(entity_type, entity_id, raw_tag))

    def remove_tag(self, entity_type: str, entity_id: str, raw_tag: str) -> list[str]:
        return _translate(lambda: self._organization.remove_tag(entity_type, entity_id, raw_tag))

    def list_notes(self, entity_type: str, entity_id: str) -> list[dict[str, Any]]:
        return _translate(lambda: self._organization.list_notes(entity_type, entity_id))

    def create_note(
        self, *, entity_type: str, entity_id: str, title: str, content: str, category: str
    ) -> dict[str, Any]:
        return _translate(
            lambda: self._organization.create_note(
                entity_type=entity_type,
                entity_id=entity_id,
                title=title,
                content=content,
                category=category,
            )
        )

    def delete_note(self, note_id: str) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            self._organization.delete_note(note_id)
            return {"deleted": True, "note_id": note_id}

        return _translate(_op)

    # --- Model Registry ---
    def create_registered_model(self, **kwargs: Any) -> dict[str, Any]:
        return _translate(lambda: self._registry.create_registered_model(**kwargs))

    def list_registered_models(self, **kwargs: Any) -> dict[str, Any]:
        return _translate(lambda: self._registry.list_registered_models(**kwargs))

    def get_registered_model(self, model_id: str) -> dict[str, Any]:
        return _translate(lambda: self._registry.get_registered_model(model_id))

    def update_registered_model(self, model_id: str, **kwargs: Any) -> dict[str, Any]:
        return _translate(lambda: self._registry.update_registered_model(model_id, **kwargs))

    def register_model_version(self, model_id: str, **kwargs: Any) -> dict[str, Any]:
        return _translate(lambda: self._registry.register_version(model_id, **kwargs))

    def get_model_version(self, version_id: str) -> dict[str, Any]:
        return _translate(lambda: self._registry.get_model_version(version_id))

    def transition_model_version_lifecycle(self, version_id: str, **kwargs: Any) -> dict[str, Any]:
        return _translate(lambda: self._registry.transition_version_lifecycle(version_id, **kwargs))

    def update_model_version_notes(self, version_id: str, **kwargs: Any) -> dict[str, Any]:
        return _translate(lambda: self._registry.update_version_user_notes(version_id, **kwargs))

    def verify_model_version_integrity(self, version_id: str) -> dict[str, Any]:
        return _translate(lambda: self._registry.verify_version_integrity(version_id))

    def get_model_card(self, version_id: str, *, fmt: str = "json") -> dict[str, Any] | str:
        def _op() -> dict[str, Any] | str:
            card = self._cards.build_model_card(version_id)
            if fmt == "markdown":
                return self._cards.render_markdown(card)
            return card

        return _translate(_op)

    def get_model_version_lineage(self, version_id: str, *, max_nodes: int = 120) -> dict[str, Any]:
        return _translate(
            lambda: self._lineage.get_model_version_lineage(version_id, max_nodes=max_nodes)
        )

    # --- Reproductions ---
    def preflight_reproduction(self, **kwargs: Any) -> dict[str, Any]:
        return _translate(lambda: self._reproduction.preflight_check(**kwargs))

    def start_reproduction(self, **kwargs: Any) -> dict[str, Any]:
        return _translate(lambda: self._reproduction.start_reproduction(**kwargs))

    def list_reproductions(self, **kwargs: Any) -> dict[str, Any]:
        return _translate(lambda: self._reproduction.list_reproductions(**kwargs))

    def get_reproduction(self, reproduction_id: str, *, auto_verify: bool = True) -> dict[str, Any]:
        return _translate(
            lambda: self._reproduction.get_reproduction(reproduction_id, auto_verify=auto_verify)
        )

    def verify_reproduction(
        self,
        reproduction_id: str,
        *,
        metric_abs_tolerance: float = 1e-4,
        fold_abs_tolerance: float = 1e-3,
    ) -> dict[str, Any]:
        return _translate(
            lambda: self._repro_verify.verify_reproduction(
                reproduction_id,
                metric_abs_tolerance=metric_abs_tolerance,
                fold_abs_tolerance=fold_abs_tolerance,
            )
        )
