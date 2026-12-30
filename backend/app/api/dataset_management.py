"""Dataset upload and lifecycle management routes (owned by task AML-021)."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.api.dependencies import (
    get_app_settings,
    get_dataset_repository,
    get_db_session,
    get_storage_service,
)
from app.core.config import Settings
from app.core.storage import StorageService
from app.models.dataset import DatasetStatus
from app.repositories.dataset_repository import (
    DEFAULT_PAGE_LIMIT,
    MAX_PAGE_LIMIT,
    DatasetRepository,
)
from app.schemas import (
    DatasetDeleteResponse,
    DatasetListResponse,
    DatasetMetadataResponse,
    DatasetUpdateRequest,
    DatasetUploadResponse,
    ErrorResponse,
    PaginationMeta,
)
from app.services.dataset_management_service import DatasetManagementService
from app.services.exceptions import DatasetValidationError

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


def _get_management_service(
    session: Session = Depends(get_db_session),  # noqa: B008
    repository: DatasetRepository = Depends(get_dataset_repository),  # noqa: B008
    storage: StorageService = Depends(get_storage_service),  # noqa: B008
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> DatasetManagementService:
    """Build a request-scoped DatasetManagementService from shared dependencies."""
    return DatasetManagementService(
        session=session,
        repository=repository,
        storage=storage,
        settings=settings,
    )


@router.post(
    "/upload",
    response_model=DatasetUploadResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def upload_dataset(
    file: UploadFile | None = File(default=None),  # noqa: B008
    display_name: str | None = Form(default=None),
    service: DatasetManagementService = Depends(_get_management_service),  # noqa: B008
) -> DatasetUploadResponse:
    """Validate, persist, and register an uploaded CSV or XLSX dataset."""
    if file is None or not file.filename or not file.filename.strip():
        raise DatasetValidationError("No dataset file was provided.")

    try:
        record = service.upload_dataset(
            file_stream=file.file,
            original_filename=file.filename,
            display_name=display_name,
        )
    finally:
        file.file.close()

    return DatasetUploadResponse.model_validate(record)


@router.get(
    "",
    response_model=DatasetListResponse,
    responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
def list_datasets(
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_LIMIT)] = DEFAULT_PAGE_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
    status_filter: Annotated[DatasetStatus | None, Query(alias="status")] = None,
    service: DatasetManagementService = Depends(_get_management_service),  # noqa: B008
) -> DatasetListResponse:
    """List uploaded datasets with bounded pagination and newest-first ordering."""
    page = service.list_datasets(limit=limit, offset=offset, status=status_filter)
    items = [DatasetMetadataResponse.model_validate(item) for item in page.items]
    has_more = (page.offset + len(items)) < page.total
    return DatasetListResponse(
        items=items,
        pagination=PaginationMeta(
            total=page.total,
            limit=page.limit,
            offset=page.offset,
            has_more=has_more,
        ),
    )


@router.get(
    "/{dataset_id}",
    response_model=DatasetMetadataResponse,
    responses={
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def get_dataset_metadata(
    dataset_id: str,
    service: DatasetManagementService = Depends(_get_management_service),  # noqa: B008
) -> DatasetMetadataResponse:
    """Retrieve metadata for a single dataset by UUID."""
    record = service.get_dataset(dataset_id)
    return DatasetMetadataResponse.model_validate(record)


@router.patch(
    "/{dataset_id}",
    response_model=DatasetMetadataResponse,
    responses={
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def rename_dataset(
    dataset_id: str,
    payload: DatasetUpdateRequest,
    service: DatasetManagementService = Depends(_get_management_service),  # noqa: B008
) -> DatasetMetadataResponse:
    """Update a dataset's display name while preserving original filename and storage key."""
    updated = service.rename_dataset(dataset_id, payload.display_name)
    return DatasetMetadataResponse.model_validate(updated)


@router.get(
    "/{dataset_id}/download",
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def download_dataset(
    dataset_id: str,
    service: DatasetManagementService = Depends(_get_management_service),  # noqa: B008
) -> StreamingResponse:
    """Stream the original uploaded dataset file with safe attachment headers.

    Security note: The original file bytes are returned unmodified rather than
    silently rewriting user data. Opening untrusted spreadsheets directly in
    Excel/Calc carries formula-execution risk if the original file contained formulas.
    """
    info = service.prepare_download(dataset_id)
    headers = {
        "Content-Disposition": f'attachment; filename="{info.download_filename}"',
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "no-store",
        "Content-Length": str(info.file_size_bytes),
    }
    return StreamingResponse(
        service.stream_dataset_file(info.storage_key),
        media_type=info.media_type,
        headers=headers,
    )


@router.delete(
    "/{dataset_id}",
    response_model=DatasetDeleteResponse,
    responses={
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def delete_dataset(
    dataset_id: str,
    service: DatasetManagementService = Depends(_get_management_service),  # noqa: B008
) -> DatasetDeleteResponse:
    """Safely remove a dataset's stored file and metadata record."""
    deleted_id = service.delete_dataset(dataset_id)
    return DatasetDeleteResponse(
        id=UUID(deleted_id),
        deleted=True,
        message="Dataset deleted successfully.",
    )
