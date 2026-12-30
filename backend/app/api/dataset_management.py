"""Dataset upload and lifecycle management routes (owned by task AML-021)."""

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from sqlalchemy.orm import Session

from app.api.dependencies import (
    get_app_settings,
    get_dataset_repository,
    get_db_session,
    get_storage_service,
)
from app.core.config import Settings
from app.core.storage import StorageService
from app.repositories.dataset_repository import DatasetRepository
from app.schemas import DatasetUploadResponse, ErrorResponse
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
