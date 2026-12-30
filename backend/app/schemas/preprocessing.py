"""Pydantic v2 request and response schemas for Preprocessing REST API endpoints."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.ml_engine.preprocessing.common import (
    MAX_PREVIEW_DISPLAY_ROWS,
    MAX_PREVIEW_ROWS_SAMPLE,
)
from app.ml_engine.preprocessing.config import PreprocessingConfig
from app.schemas.common import PaginationMeta


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PreprocessingRecommendationsRequest(_StrictModel):
    target_column: str | None = Field(default=None, min_length=1, max_length=256)


class PreprocessingValidateRequest(_StrictModel):
    config: PreprocessingConfig


class PreprocessingPreviewRequest(_StrictModel):
    config: PreprocessingConfig
    max_sample_rows: int = Field(default=MAX_PREVIEW_ROWS_SAMPLE, ge=1, le=MAX_PREVIEW_ROWS_SAMPLE)
    display_rows: int = Field(default=10, ge=1, le=MAX_PREVIEW_DISPLAY_ROWS)


class PreprocessingConfigCreateRequest(_StrictModel):
    config: PreprocessingConfig


class PreprocessingConfigUpdateRequest(_StrictModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)
    config: PreprocessingConfig | None = None


class PreprocessingConfigDuplicateRequest(_StrictModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)


class PreprocessingConfigRecordResponse(BaseModel):
    id: str
    dataset_id: str
    dataset_checksum: str
    checksum_matches_dataset: bool
    name: str
    description: str
    schema_version: str
    version: int
    target_column: str | None
    config: PreprocessingConfig
    created_at: str
    updated_at: str


class PreprocessingConfigListResponse(BaseModel):
    items: list[PreprocessingConfigRecordResponse]
    pagination: PaginationMeta


class PreprocessingConfigDeleteResponse(BaseModel):
    id: str
    deleted: bool


class PreprocessingOptionsResponse(BaseModel):
    dataset_id: str
    display_name: str
    dataset_checksum: str
    row_count: int
    column_count: int
    columns: list[dict[str, Any]]
    stage_order: dict[str, int]
    operations: list[dict[str, Any]]
    limits: dict[str, int]
    guidance: dict[str, Any]
