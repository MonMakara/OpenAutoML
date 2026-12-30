"""Pydantic v2 request and response schemas for ML Experiment Configuration API endpoints."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.ml_engine.experiments.config import ExperimentConfig
from app.schemas.common import PaginationMeta


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProblemRecommendationRequest(_StrictModel):
    target_column: str = Field(..., min_length=1, max_length=256)


class ExperimentCreateRequest(_StrictModel):
    dataset_id: str = Field(..., min_length=1, max_length=64)
    config: ExperimentConfig


class ExperimentUpdateRequest(_StrictModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)
    config: ExperimentConfig | None = None


class ExperimentDuplicateRequest(_StrictModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)


class ExperimentRecordResponse(BaseModel):
    id: str
    dataset_id: str
    dataset_display_name: str | None
    dataset_checksum: str
    checksum_matches_dataset: bool
    preprocessing_config_id: str | None
    preprocessing_config_version: int | None
    name: str
    description: str
    target_column: str
    problem_type: str
    status: str
    schema_version: str
    version: int
    latest_split_id: str | None
    config: ExperimentConfig
    created_at: str
    updated_at: str


class ExperimentListResponse(BaseModel):
    items: list[ExperimentRecordResponse]
    pagination: PaginationMeta


class ExperimentDeleteResponse(BaseModel):
    id: str
    deleted: bool


class DatasetSplitResponse(BaseModel):
    split_id: str
    experiment_id: str
    dataset_id: str
    dataset_checksum: str
    checksum_matches_dataset: bool
    experiment_version: int
    mode: str
    strategy: str
    random_state: int | None
    manifest_sha256: str
    train_count: int
    validation_count: int
    test_count: int
    excluded_count: int
    quality: dict[str, Any]
    created_at: str


class ExperimentSnapshotResponse(BaseModel):
    id: str
    experiment_id: str
    dataset_id: str
    dataset_checksum: str
    experiment_version: int
    split_id: str | None
    snapshot_sha256: str
    snapshot: dict[str, Any]
    created_at: str
