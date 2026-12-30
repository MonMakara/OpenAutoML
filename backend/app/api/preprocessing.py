"""Data Preprocessing & Feature Engineering REST API routes (Milestone 4 / AML-040)."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile, status

from app.api.dependencies import get_dataset_access_service
from app.core.database import DatabaseManager
from app.ml_engine.preprocessing.common import MAX_CONFIG_IMPORT_BYTES
from app.repositories.preprocessing_repository import (
    DEFAULT_CONFIG_LIST_LIMIT,
    MAX_CONFIG_LIST_LIMIT,
)
from app.schemas import ErrorResponse
from app.schemas.preprocessing import (
    PreprocessingConfigCreateRequest,
    PreprocessingConfigDeleteResponse,
    PreprocessingConfigDuplicateRequest,
    PreprocessingConfigListResponse,
    PreprocessingConfigRecordResponse,
    PreprocessingConfigUpdateRequest,
    PreprocessingOptionsResponse,
    PreprocessingPreviewRequest,
    PreprocessingRecommendationsRequest,
    PreprocessingValidateRequest,
)
from app.services.dataset_access import DatasetAccessService
from app.services.preprocessing_service import PreprocessingCache, PreprocessingService

router = APIRouter(tags=["preprocessing"])

_COMMON_ERRORS = {
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    500: {"model": ErrorResponse},
}


def _get_preprocessing_cache(request: Request) -> PreprocessingCache:
    cache = getattr(request.app.state, "preprocessing_cache", None)
    if cache is None:
        cache = PreprocessingCache()
        request.app.state.preprocessing_cache = cache
    return cache


def _get_preprocessing_service(
    request: Request,
    access_service: DatasetAccessService = Depends(get_dataset_access_service),  # noqa: B008
    cache: PreprocessingCache = Depends(_get_preprocessing_cache),  # noqa: B008
) -> PreprocessingService:
    db_manager: DatabaseManager = request.app.state.db_manager
    return PreprocessingService(access_service=access_service, db_manager=db_manager, cache=cache)


@router.get(
    "/api/datasets/{dataset_id}/preprocessing/options",
    response_model=PreprocessingOptionsResponse,
    responses=_COMMON_ERRORS,
)
def get_preprocessing_options_endpoint(
    dataset_id: str,
    service: PreprocessingService = Depends(_get_preprocessing_service),  # noqa: B008
) -> PreprocessingOptionsResponse:
    """Return available allowlisted operations, column catalog, limits, and guidance."""
    return service.get_options(dataset_id)


@router.post(
    "/api/datasets/{dataset_id}/preprocessing/recommendations",
    responses=_COMMON_ERRORS,
)
def post_preprocessing_recommendations_endpoint(
    dataset_id: str,
    payload: PreprocessingRecommendationsRequest | None = None,
    service: PreprocessingService = Depends(_get_preprocessing_service),  # noqa: B008
) -> dict[str, Any]:
    """Generate deterministic rule-based preprocessing recommendations and starter config."""
    req = payload or PreprocessingRecommendationsRequest()
    return service.get_recommendations(dataset_id, target_column=req.target_column)


@router.post(
    "/api/datasets/{dataset_id}/preprocessing/validate",
    responses=_COMMON_ERRORS,
)
def post_preprocessing_validate_endpoint(
    dataset_id: str,
    payload: PreprocessingValidateRequest,
    service: PreprocessingService = Depends(_get_preprocessing_service),  # noqa: B008
) -> dict[str, Any]:
    """Validate a declarative preprocessing configuration against a dataset."""
    return service.validate_config(dataset_id, payload.config)


@router.post(
    "/api/datasets/{dataset_id}/preprocessing/preview",
    responses=_COMMON_ERRORS,
)
def post_preprocessing_preview_endpoint(
    dataset_id: str,
    payload: PreprocessingPreviewRequest,
    service: PreprocessingService = Depends(_get_preprocessing_service),  # noqa: B008
) -> dict[str, Any]:
    """Run an isolated exploratory before-and-after preprocessing preview."""
    return service.preview_config(
        dataset_id,
        payload.config,
        max_sample_rows=payload.max_sample_rows,
        display_rows=payload.display_rows,
    )


@router.post(
    "/api/datasets/{dataset_id}/preprocessing/configurations",
    response_model=PreprocessingConfigRecordResponse,
    status_code=status.HTTP_201_CREATED,
    responses=_COMMON_ERRORS,
)
def create_preprocessing_configuration_endpoint(
    dataset_id: str,
    payload: PreprocessingConfigCreateRequest,
    service: PreprocessingService = Depends(_get_preprocessing_service),  # noqa: B008
) -> PreprocessingConfigRecordResponse:
    """Validate and persist a declarative preprocessing configuration."""
    return service.create_configuration(dataset_id, payload.config)


@router.get(
    "/api/datasets/{dataset_id}/preprocessing/configurations",
    response_model=PreprocessingConfigListResponse,
    responses=_COMMON_ERRORS,
)
def list_preprocessing_configurations_endpoint(
    dataset_id: str,
    limit: Annotated[int, Query(ge=1, le=MAX_CONFIG_LIST_LIMIT)] = DEFAULT_CONFIG_LIST_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: PreprocessingService = Depends(_get_preprocessing_service),  # noqa: B008
) -> PreprocessingConfigListResponse:
    """List saved preprocessing configurations for a dataset with bounded pagination."""
    return service.list_configurations(dataset_id, limit=limit, offset=offset)


@router.get(
    "/api/preprocessing/configurations/{configuration_id}",
    response_model=PreprocessingConfigRecordResponse,
    responses=_COMMON_ERRORS,
)
def get_preprocessing_configuration_endpoint(
    configuration_id: str,
    service: PreprocessingService = Depends(_get_preprocessing_service),  # noqa: B008
) -> PreprocessingConfigRecordResponse:
    """Retrieve a persisted preprocessing configuration by ID."""
    return service.get_configuration(configuration_id)


@router.patch(
    "/api/preprocessing/configurations/{configuration_id}",
    response_model=PreprocessingConfigRecordResponse,
    responses=_COMMON_ERRORS,
)
def update_preprocessing_configuration_endpoint(
    configuration_id: str,
    payload: PreprocessingConfigUpdateRequest,
    service: PreprocessingService = Depends(_get_preprocessing_service),  # noqa: B008
) -> PreprocessingConfigRecordResponse:
    """Update a persisted preprocessing configuration and increment its version."""
    return service.update_configuration(configuration_id, payload)


@router.post(
    "/api/preprocessing/configurations/{configuration_id}/duplicate",
    response_model=PreprocessingConfigRecordResponse,
    status_code=status.HTTP_201_CREATED,
    responses=_COMMON_ERRORS,
)
def duplicate_preprocessing_configuration_endpoint(
    configuration_id: str,
    payload: PreprocessingConfigDuplicateRequest | None = None,
    service: PreprocessingService = Depends(_get_preprocessing_service),  # noqa: B008
) -> PreprocessingConfigRecordResponse:
    """Duplicate an existing preprocessing configuration into a new version-1 copy."""
    req = payload or PreprocessingConfigDuplicateRequest()
    return service.duplicate_configuration(configuration_id, new_name=req.name)


@router.delete(
    "/api/preprocessing/configurations/{configuration_id}",
    response_model=PreprocessingConfigDeleteResponse,
    responses=_COMMON_ERRORS,
)
def delete_preprocessing_configuration_endpoint(
    configuration_id: str,
    service: PreprocessingService = Depends(_get_preprocessing_service),  # noqa: B008
) -> PreprocessingConfigDeleteResponse:
    """Delete a persisted preprocessing configuration."""
    return service.delete_configuration(configuration_id)


@router.get(
    "/api/preprocessing/configurations/{configuration_id}/export",
    responses=_COMMON_ERRORS,
)
def export_preprocessing_configuration_endpoint(
    configuration_id: str,
    service: PreprocessingService = Depends(_get_preprocessing_service),  # noqa: B008
) -> Response:
    """Download a persisted declarative preprocessing configuration as strict JSON."""
    content, filename = service.export_configuration(configuration_id)
    return Response(
        content=content,
        media_type="application/json; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )


@router.post(
    "/api/datasets/{dataset_id}/preprocessing/configurations/import",
    responses=_COMMON_ERRORS,
)
async def import_preprocessing_configuration_endpoint(
    dataset_id: str,
    file: UploadFile = File(...),  # noqa: B008
    service: PreprocessingService = Depends(_get_preprocessing_service),  # noqa: B008
) -> dict[str, Any]:
    """Upload and validate a JSON preprocessing configuration for review before saving."""
    # Read strictly up to MAX_CONFIG_IMPORT_BYTES + 1 to enforce size bound without unbounded memory.
    raw = await file.read(MAX_CONFIG_IMPORT_BYTES + 1)
    return service.import_configuration(dataset_id, raw, filename=file.filename)
