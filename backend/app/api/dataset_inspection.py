"""Dataset preview and exploratory analysis routes (owned by task AML-022)."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_dataset_access_service
from app.schemas import DatasetPreviewResponse, ErrorResponse
from app.schemas.dataset import MAX_PREVIEW_ROWS
from app.services.dataset_access import DatasetAccessService
from app.services.dataset_inspection_service import DatasetInspectionService

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


def _get_inspection_service(
    access_service: DatasetAccessService = Depends(get_dataset_access_service),  # noqa: B008
) -> DatasetInspectionService:
    """Build a request-scoped DatasetInspectionService from shared dependencies."""
    return DatasetInspectionService(access_service=access_service)


@router.get(
    "/{dataset_id}/preview",
    response_model=DatasetPreviewResponse,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def get_dataset_preview_endpoint(
    dataset_id: str,
    page: Annotated[int | None, Query(ge=1)] = None,
    page_size: Annotated[int | None, Query(ge=1, le=MAX_PREVIEW_ROWS)] = None,
    rows: Annotated[int | None, Query(ge=1, le=MAX_PREVIEW_ROWS)] = None,
    offset: Annotated[int | None, Query(ge=0)] = None,
    service: DatasetInspectionService = Depends(_get_inspection_service),  # noqa: B008
) -> DatasetPreviewResponse:
    """Return a bounded, deterministically paginated preview of a stored dataset."""
    return service.get_preview(
        dataset_id,
        page=page,
        page_size=page_size,
        rows=rows,
        offset=offset,
    )
