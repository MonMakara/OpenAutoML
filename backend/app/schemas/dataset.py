"""Shared Pydantic v2 schemas for dataset management, preview, and analysis APIs.

Serialization rules (strict RFC 8259 JSON):
- Missing values (`NaN`, `NaT`, `pd.NA`, `None`) serialize as `null`.
- Non-finite numerical values (`inf`, `-inf`) serialize as `null`.
- Date/time values (`datetime`, `date`, `time`, `pd.Timestamp`) serialize as ISO-8601 strings.
- Unsupported Python objects serialize via safe string fallback rather than failing JSON encoding.
- Internal storage keys and absolute OS filesystem paths are NEVER included in API schemas.
"""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.dataset import DatasetFormat, DatasetStatus
from app.repositories.dataset_repository import DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT
from app.schemas.common import PaginationMeta

DEFAULT_PREVIEW_ROWS = 10
MAX_PREVIEW_ROWS = 100


class ColumnSummary(BaseModel):
    """Basic statistical and type summary for a single dataset column."""

    name: str
    dtype: str
    inferred_type: Literal["numerical", "categorical"]
    missing_count: int
    missing_percentage: float
    unique_count: int
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    median: float | None = None


class DatasetAnalysis(BaseModel):
    """Summary metrics and column-level details for a tabular dataset."""

    row_count: int
    column_count: int
    duplicate_row_count: int
    total_missing_values: int
    numerical_columns: list[str]
    categorical_columns: list[str]
    columns: list[ColumnSummary]


class DatasetPreview(BaseModel):
    """First N rows of a dataset in strict JSON-friendly format."""

    columns: list[str]
    rows: list[dict[str, Any]]
    total_rows: int
    preview_rows: int


class DatasetMetadataResponse(BaseModel):
    """Public dataset metadata contract (excludes internal storage keys and OS paths)."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    display_name: str
    original_filename: str
    file_format: DatasetFormat
    file_size_bytes: int = Field(gt=0)
    sha256_checksum: str = Field(min_length=64, max_length=64)
    row_count: int | None = Field(default=None, ge=0)
    column_count: int | None = Field(default=None, ge=0)
    status: DatasetStatus
    created_at: datetime
    updated_at: datetime


class DatasetUploadResponse(DatasetMetadataResponse):
    """Response payload for `POST /api/datasets/upload` (HTTP 201)."""


class DatasetUpdateRequest(BaseModel):
    """Request payload for `PATCH /api/datasets/{dataset_id}`."""

    display_name: str = Field(min_length=1, max_length=120)

    @field_validator("display_name")
    @classmethod
    def validate_display_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("display_name cannot be blank.")
        return cleaned


class DatasetListQuery(BaseModel):
    """Validated query parameters for `GET /api/datasets`."""

    limit: int = Field(default=DEFAULT_PAGE_LIMIT, ge=1, le=MAX_PAGE_LIMIT)
    offset: int = Field(default=0, ge=0)
    status: DatasetStatus | None = None


class DatasetListResponse(BaseModel):
    """Paginated response payload for `GET /api/datasets`."""

    items: list[DatasetMetadataResponse]
    pagination: PaginationMeta


class DatasetDeleteResponse(BaseModel):
    """Response payload for `DELETE /api/datasets/{dataset_id}`."""

    id: UUID
    deleted: bool = True
    message: str = "Dataset deleted successfully."


class DatasetPreviewQuery(BaseModel):
    """Validated query parameters for `GET /api/datasets/{dataset_id}/preview`."""

    rows: int = Field(default=DEFAULT_PREVIEW_ROWS, ge=1, le=MAX_PREVIEW_ROWS)
    offset: int = Field(default=0, ge=0)


class DatasetPreviewResponse(DatasetPreview):
    """Response payload for `GET /api/datasets/{dataset_id}/preview`."""

    dataset_id: UUID
    offset: int = Field(default=0, ge=0)
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=DEFAULT_PREVIEW_ROWS, ge=1, le=MAX_PREVIEW_ROWS)
    total_pages: int = Field(default=1, ge=0)
    has_previous: bool = False
    has_next: bool = False
    column_dtypes: dict[str, str] = Field(default_factory=dict)


class DatasetAnalysisResponse(DatasetAnalysis):
    """Response payload for `GET /api/datasets/{dataset_id}/analysis`."""

    dataset_id: UUID
