"""REST API router for Milestone 12: Experiment Lifecycle, Dataset Versions, Registry & Repro."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import Response

from app.schemas import ErrorResponse
from app.schemas.lifecycle import (
    BindDatasetVersionRequest,
    ExperimentArchiveRequest,
    ExperimentImportRequest,
    ExperimentMetadataUpdateRequest,
    HistoricalComparisonRequest,
    ModelVersionLifecycleRequest,
    ModelVersionNotesRequest,
    ModelVersionRegisterRequest,
    NoteCreateRequest,
    RegisteredModelCreateRequest,
    RegisteredModelUpdateRequest,
    ReproductionPreflightRequest,
    ReproductionStartRequest,
    ReproductionVerifyRequest,
    TagCreateRequest,
)
from app.services.lifecycle_service import LifecycleApplicationService

router = APIRouter(tags=["lifecycle", "registry", "reproducibility"])

_COMMON_ERRORS = {
    400: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    500: {"model": ErrorResponse},
}

_SAFE_DOWNLOAD_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}


def _get_lifecycle_service(request: Request) -> LifecycleApplicationService:
    return LifecycleApplicationService(
        db_manager=request.app.state.db_manager,
        storage_service=request.app.state.storage_service,
        settings=request.app.state.settings,
        training_executor=request.app.state.training_executor,
        optimization_executor=request.app.state.optimization_executor,
    )


# ---------------------------------------------------------------------------
# Dataset Version Management
# ---------------------------------------------------------------------------


@router.get("/api/datasets/{dataset_id}/versions", responses=_COMMON_ERRORS)
def list_dataset_versions_endpoint(
    dataset_id: str,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    versions = service.list_dataset_versions(dataset_id)
    return {"dataset_id": dataset_id, "versions": versions, "total": len(versions)}


@router.post("/api/datasets/{dataset_id}/versions", status_code=201, responses=_COMMON_ERRORS)
def upload_dataset_version_endpoint(
    dataset_id: str,
    file: UploadFile = File(...),  # noqa: B008
    description: Annotated[str, Form()] = "",
    display_name: Annotated[str | None, Form()] = None,
    activate: Annotated[bool, Form()] = False,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.upload_dataset_version(
        dataset_id,
        stream=file.file,
        original_filename=file.filename or "dataset.csv",
        description=description,
        display_name=display_name,
        activate=activate,
    )


@router.get("/api/datasets/{dataset_id}/versions/compare", responses=_COMMON_ERRORS)
def compare_dataset_versions_endpoint(
    dataset_id: str,
    base_version_id: Annotated[str, Query(min_length=1)],
    target_version_id: Annotated[str, Query(min_length=1)],
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.compare_dataset_versions(dataset_id, base_version_id, target_version_id)


@router.get("/api/datasets/{dataset_id}/versions/{version_id}", responses=_COMMON_ERRORS)
def get_dataset_version_endpoint(
    dataset_id: str,
    version_id: str,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.get_dataset_version(dataset_id, version_id)


@router.post("/api/datasets/{dataset_id}/versions/{version_id}/restore", responses=_COMMON_ERRORS)
def restore_dataset_version_endpoint(
    dataset_id: str,
    version_id: str,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.restore_dataset_version(dataset_id, version_id)


@router.get(
    "/api/datasets/{dataset_id}/versions/{version_id}/dependencies", responses=_COMMON_ERRORS
)
def get_dataset_version_dependencies_endpoint(
    dataset_id: str,
    version_id: str,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    # Ensure version belongs to dataset before returning dependency graph.
    service.get_dataset_version(dataset_id, version_id)
    return service.inspect_dependencies("dataset_version", version_id)


@router.delete("/api/datasets/{dataset_id}/versions/{version_id}", responses=_COMMON_ERRORS)
def delete_dataset_version_endpoint(
    dataset_id: str,
    version_id: str,
    force: Annotated[bool, Query()] = False,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.delete_dataset_version(dataset_id, version_id, force=force)


# ---------------------------------------------------------------------------
# Experiment Lifecycle, Config Versions, Timeline, Lineage, Comparison, Portability
# (Static paths intentionally declared before dynamic /{experiment_id} paths)
# ---------------------------------------------------------------------------


@router.get("/api/experiments/lifecycle/search", responses=_COMMON_ERRORS)
def search_experiments_endpoint(
    dataset_id: Annotated[str | None, Query()] = None,
    problem_type: Annotated[str | None, Query()] = None,
    status: Annotated[str | None, Query()] = None,
    include_archived: Annotated[bool, Query()] = False,
    pinned_only: Annotated[bool, Query()] = False,
    search: Annotated[str | None, Query(max_length=120)] = None,
    tag: Annotated[str | None, Query(max_length=64)] = None,
    sort_by: Annotated[str, Query()] = "updated_desc",
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.search_experiments(
        dataset_id=dataset_id,
        problem_type=problem_type,
        status=status,
        include_archived=include_archived,
        pinned_only=pinned_only,
        search=search,
        tag=tag,
        sort_by=sort_by,
        limit=limit,
        offset=offset,
    )


@router.get("/api/experiments/versions/compare", responses=_COMMON_ERRORS)
def compare_config_versions_endpoint(
    base_version_id: Annotated[str, Query(min_length=1)],
    target_version_id: Annotated[str, Query(min_length=1)],
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.compare_config_versions(base_version_id, target_version_id)


@router.post("/api/experiments/compare-historical", responses=_COMMON_ERRORS)
def compare_historical_entries_endpoint(
    payload: HistoricalComparisonRequest,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.compare_historical_entries(
        training_run_ids=payload.training_run_ids,
        optimization_run_ids=payload.optimization_run_ids,
        model_version_ids=payload.model_version_ids,
    )


@router.post("/api/experiments/import", responses=_COMMON_ERRORS)
def import_experiment_endpoint(
    payload: ExperimentImportRequest,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.import_experiment(
        raw_bytes=payload.payload_json.encode("utf-8"),
        target_dataset_id=payload.target_dataset_id,
        confirmed_review=payload.confirmed_review,
        name_override=payload.name_override,
        filename=payload.filename,
    )


@router.get("/api/experiments/{experiment_id}/overview", responses=_COMMON_ERRORS)
def get_experiment_overview_endpoint(
    experiment_id: str,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.get_experiment_overview(experiment_id)


@router.post("/api/experiments/{experiment_id}/archive", responses=_COMMON_ERRORS)
def archive_experiment_endpoint(
    experiment_id: str,
    payload: ExperimentArchiveRequest | None = None,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    reason = payload.reason if payload is not None else ""
    return service.archive_experiment(experiment_id, reason=reason)


@router.post("/api/experiments/{experiment_id}/restore", responses=_COMMON_ERRORS)
def restore_experiment_endpoint(
    experiment_id: str,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.restore_experiment(experiment_id)


@router.patch("/api/experiments/{experiment_id}/metadata", responses=_COMMON_ERRORS)
def update_experiment_metadata_endpoint(
    experiment_id: str,
    payload: ExperimentMetadataUpdateRequest,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.update_experiment_metadata(
        experiment_id,
        name=payload.name,
        description=payload.description,
        notes=payload.notes,
        is_pinned=payload.is_pinned,
    )


@router.post("/api/experiments/{experiment_id}/dataset-version", responses=_COMMON_ERRORS)
def bind_experiment_dataset_version_endpoint(
    experiment_id: str,
    payload: BindDatasetVersionRequest,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.bind_dataset_version(experiment_id, payload.version_id)


@router.get("/api/experiments/{experiment_id}/timeline", responses=_COMMON_ERRORS)
def get_experiment_timeline_endpoint(
    experiment_id: str,
    actor_type: Annotated[str | None, Query()] = None,
    event_type: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.get_experiment_timeline(
        experiment_id,
        actor_type=actor_type,
        event_type=event_type,
        limit=limit,
        offset=offset,
    )


@router.get("/api/experiments/{experiment_id}/versions", responses=_COMMON_ERRORS)
def list_experiment_config_versions_endpoint(
    experiment_id: str,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    versions = service.list_experiment_config_versions(experiment_id)
    return {"experiment_id": experiment_id, "versions": versions, "total": len(versions)}


@router.get("/api/experiments/{experiment_id}/lineage", responses=_COMMON_ERRORS)
def get_experiment_lineage_endpoint(
    experiment_id: str,
    max_nodes: Annotated[int, Query(ge=10, le=150)] = 120,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.get_experiment_lineage(experiment_id, max_nodes=max_nodes)


@router.get("/api/experiments/{experiment_id}/export", responses=_COMMON_ERRORS)
def export_experiment_endpoint(
    experiment_id: str,
    format: Annotated[str, Query()] = "json_config",
    run_type: Annotated[str | None, Query()] = None,
    run_id: Annotated[str | None, Query()] = None,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> Response:
    content, media_type, filename = service.export_experiment(
        experiment_id, export_format=format, run_type=run_type, run_id=run_id
    )
    headers = {
        **_SAFE_DOWNLOAD_HEADERS,
        "Content-Disposition": f'attachment; filename="{filename}"',
    }
    return Response(content=content, media_type=media_type, headers=headers)


# ---------------------------------------------------------------------------
# Generic Lifecycle Dependencies, Tags & Sanitized Notes
# ---------------------------------------------------------------------------


@router.get("/api/lifecycle/{entity_type}/{entity_id}/dependencies", responses=_COMMON_ERRORS)
def inspect_dependencies_endpoint(
    entity_type: str,
    entity_id: str,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.inspect_dependencies(entity_type, entity_id)


@router.delete("/api/lifecycle/artifacts/{artifact_source}/{artifact_id}", responses=_COMMON_ERRORS)
def delete_artifact_endpoint(
    artifact_source: str,
    artifact_id: str,
    force: Annotated[bool, Query()] = False,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.delete_artifact(artifact_source, artifact_id, force=force)


@router.get("/api/lifecycle/{entity_type}/{entity_id}/tags", responses=_COMMON_ERRORS)
def list_tags_endpoint(
    entity_type: str,
    entity_id: str,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    tags = service.list_tags(entity_type, entity_id)
    return {"entity_type": entity_type, "entity_id": entity_id, "tags": tags}


@router.post(
    "/api/lifecycle/{entity_type}/{entity_id}/tags", status_code=201, responses=_COMMON_ERRORS
)
def add_tag_endpoint(
    entity_type: str,
    entity_id: str,
    payload: TagCreateRequest,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    tags = service.add_tag(entity_type, entity_id, payload.tag)
    return {"entity_type": entity_type, "entity_id": entity_id, "tags": tags}


@router.delete("/api/lifecycle/{entity_type}/{entity_id}/tags/{tag}", responses=_COMMON_ERRORS)
def remove_tag_endpoint(
    entity_type: str,
    entity_id: str,
    tag: str,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    tags = service.remove_tag(entity_type, entity_id, tag)
    return {"entity_type": entity_type, "entity_id": entity_id, "tags": tags}


@router.get("/api/lifecycle/{entity_type}/{entity_id}/notes", responses=_COMMON_ERRORS)
def list_notes_endpoint(
    entity_type: str,
    entity_id: str,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    notes = service.list_notes(entity_type, entity_id)
    return {"entity_type": entity_type, "entity_id": entity_id, "notes": notes}


@router.post(
    "/api/lifecycle/{entity_type}/{entity_id}/notes", status_code=201, responses=_COMMON_ERRORS
)
def create_note_endpoint(
    entity_type: str,
    entity_id: str,
    payload: NoteCreateRequest,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.create_note(
        entity_type=entity_type,
        entity_id=entity_id,
        title=payload.title,
        content=payload.content,
        category=payload.category,
    )


@router.delete("/api/lifecycle/notes/{note_id}", responses=_COMMON_ERRORS)
def delete_note_endpoint(
    note_id: str,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.delete_note(note_id)


# ---------------------------------------------------------------------------
# Centralized Model Registry, Model Versions, Model Cards & Lineage
# ---------------------------------------------------------------------------


@router.post("/api/models/registry", status_code=201, responses=_COMMON_ERRORS)
def create_registered_model_endpoint(
    payload: RegisteredModelCreateRequest,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.create_registered_model(**payload.model_dump())


@router.get("/api/models/registry", responses=_COMMON_ERRORS)
def list_registered_models_endpoint(
    problem_type: Annotated[str | None, Query()] = None,
    include_archived: Annotated[bool, Query()] = False,
    search: Annotated[str | None, Query(max_length=120)] = None,
    tag: Annotated[str | None, Query(max_length=64)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.list_registered_models(
        problem_type=problem_type,
        include_archived=include_archived,
        search=search,
        tag=tag,
        limit=limit,
        offset=offset,
    )


@router.get("/api/models/registry/{model_id}", responses=_COMMON_ERRORS)
def get_registered_model_endpoint(
    model_id: str,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.get_registered_model(model_id)


@router.patch("/api/models/registry/{model_id}", responses=_COMMON_ERRORS)
def update_registered_model_endpoint(
    model_id: str,
    payload: RegisteredModelUpdateRequest,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.update_registered_model(model_id, **payload.model_dump())


@router.post("/api/models/registry/{model_id}/versions", status_code=201, responses=_COMMON_ERRORS)
def register_model_version_endpoint(
    model_id: str,
    payload: ModelVersionRegisterRequest,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.register_model_version(model_id, **payload.model_dump())


@router.get("/api/models/versions/{version_id}", responses=_COMMON_ERRORS)
def get_model_version_endpoint(
    version_id: str,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.get_model_version(version_id)


@router.patch("/api/models/versions/{version_id}/lifecycle", responses=_COMMON_ERRORS)
def transition_model_version_lifecycle_endpoint(
    version_id: str,
    payload: ModelVersionLifecycleRequest,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.transition_model_version_lifecycle(version_id, **payload.model_dump())


@router.patch("/api/models/versions/{version_id}/notes", responses=_COMMON_ERRORS)
def update_model_version_notes_endpoint(
    version_id: str,
    payload: ModelVersionNotesRequest,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.update_model_version_notes(version_id, **payload.model_dump())


@router.get("/api/models/versions/{version_id}/integrity", responses=_COMMON_ERRORS)
def verify_model_version_integrity_endpoint(
    version_id: str,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.verify_model_version_integrity(version_id)


@router.get("/api/models/versions/{version_id}/card", responses=_COMMON_ERRORS)
def get_model_card_endpoint(
    version_id: str,
    format: Annotated[str, Query()] = "json",
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> Any:
    if format == "markdown":
        md = service.get_model_card(version_id, fmt="markdown")
        md_text = md if isinstance(md, str) else str(md)
        headers = {
            **_SAFE_DOWNLOAD_HEADERS,
            "Content-Disposition": f'attachment; filename="model-card-{version_id[:8]}.md"',
        }
        return Response(
            content=md_text.encode("utf-8"),
            media_type="text/markdown; charset=utf-8",
            headers=headers,
        )
    return service.get_model_card(version_id, fmt="json")


@router.get("/api/models/versions/{version_id}/lineage", responses=_COMMON_ERRORS)
def get_model_version_lineage_endpoint(
    version_id: str,
    max_nodes: Annotated[int, Query(ge=10, le=150)] = 120,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.get_model_version_lineage(version_id, max_nodes=max_nodes)


# ---------------------------------------------------------------------------
# Controlled Experiment Reproductions
# ---------------------------------------------------------------------------


@router.post("/api/reproductions/preflight", responses=_COMMON_ERRORS)
def preflight_reproduction_endpoint(
    payload: ReproductionPreflightRequest,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.preflight_reproduction(**payload.model_dump())


@router.post("/api/reproductions", status_code=201, responses=_COMMON_ERRORS)
def start_reproduction_endpoint(
    payload: ReproductionStartRequest,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.start_reproduction(**payload.model_dump())


@router.get("/api/reproductions", responses=_COMMON_ERRORS)
def list_reproductions_endpoint(
    experiment_id: Annotated[str | None, Query()] = None,
    reference_run_id: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.list_reproductions(
        experiment_id=experiment_id,
        reference_run_id=reference_run_id,
        limit=limit,
        offset=offset,
    )


@router.get("/api/reproductions/{reproduction_id}", responses=_COMMON_ERRORS)
def get_reproduction_endpoint(
    reproduction_id: str,
    auto_verify: Annotated[bool, Query()] = True,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    return service.get_reproduction(reproduction_id, auto_verify=auto_verify)


@router.post("/api/reproductions/{reproduction_id}/verify", responses=_COMMON_ERRORS)
def verify_reproduction_endpoint(
    reproduction_id: str,
    payload: ReproductionVerifyRequest | None = None,
    service: LifecycleApplicationService = Depends(_get_lifecycle_service),  # noqa: B008
) -> dict[str, Any]:
    req = payload or ReproductionVerifyRequest()
    return service.verify_reproduction(
        reproduction_id,
        metric_abs_tolerance=req.metric_abs_tolerance,
        fold_abs_tolerance=req.fold_abs_tolerance,
    )
