"""Pydantic v2 request and response schemas for Supervised Training REST API."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.ml_engine.training.configuration import TrainingRunConfig
from app.schemas.common import PaginationMeta


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TrainingRunSubmitRequest(_StrictModel):
    experiment_id: str = Field(..., min_length=1, max_length=64)
    config: TrainingRunConfig = Field(default_factory=TrainingRunConfig)


class TrainingRefitRequest(_StrictModel):
    candidate_id: str = Field(..., min_length=1, max_length=64)
    include_validation_in_refit: bool = False


class TrainingCandidateSummaryResponse(BaseModel):
    id: str
    training_run_id: str
    execution_order: int
    model_id: str
    display_name: str
    label: str
    is_baseline: bool
    status: str
    evaluation_source: str | None
    primary_metric_name: str
    primary_metric_value: float | None
    primary_metric_std: float | None
    rank: int | None
    eligible_for_ranking: bool
    ineligibility_reason: str | None
    total_folds: int
    successful_folds: int
    failed_folds: int
    fit_duration_seconds: float
    validation_duration_seconds: float
    total_duration_seconds: float
    warnings: list[str]
    error_code: str | None
    error_message: str | None
    aggregated_metrics: dict[str, Any]


class TrainingCandidateDetailResponse(TrainingCandidateSummaryResponse):
    hyperparameters: dict[str, Any]
    effective_hyperparameters: dict[str, Any]
    applied_adjustments: list[str]
    validation_metrics: dict[str, Any] | None
    label_mapping: dict[str, Any] | None
    target_metadata: dict[str, Any] | None = None
    target_transform_method: str | None = None
    diagnostics: dict[str, Any] | None = None
    fold_results: list[dict[str, Any]]


class TrainingArtifactResponse(BaseModel):
    """API-safe internal artifact metadata (never exposes storage_key or OS filesystem paths)."""

    id: str
    training_run_id: str
    candidate_id: str
    experiment_id: str
    dataset_id: str
    dataset_checksum: str
    split_id: str
    model_id: str
    sha256_checksum: str
    size_bytes: int
    refit_partitions_used: list[str]
    refit_row_count: int
    held_out_test_row_count: int
    metadata: dict[str, Any]
    created_at: str


class TrainingRunSummaryResponse(BaseModel):
    id: str
    experiment_id: str
    experiment_name: str | None
    snapshot_id: str | None
    dataset_id: str
    dataset_display_name: str | None
    dataset_checksum: str
    split_id: str
    name: str
    problem_type: str
    profile: str
    primary_metric: str
    evaluation_source: str | None
    status: str
    current_stage: str
    total_candidates: int
    completed_candidates: int
    failed_candidates: int
    selected_candidate_id: str | None
    top_eligible_model_id: str | None
    top_eligible_label: str | None
    top_eligible_score: float | None
    duration_seconds: float | None
    started_at: str | None
    completed_at: str | None
    created_at: str
    updated_at: str


class TrainingRunDetailResponse(TrainingRunSummaryResponse):
    current_model_id: str | None
    current_model_label: str | None
    current_fold: int
    total_folds: int
    cancel_requested: bool
    run_config: dict[str, Any]
    comparison: dict[str, Any] | None
    warnings: list[str]
    error_message: str | None
    candidates: list[TrainingCandidateSummaryResponse]
    artifacts: list[TrainingArtifactResponse]


class TrainingRunListResponse(BaseModel):
    items: list[TrainingRunSummaryResponse]
    pagination: PaginationMeta


class TrainingRunStatusResponse(BaseModel):
    id: str
    experiment_id: str
    name: str
    problem_type: str
    status: str
    current_stage: str
    current_model_id: str | None
    current_model_label: str | None
    current_fold: int
    total_folds: int
    total_candidates: int
    completed_candidates: int
    failed_candidates: int
    cancel_requested: bool
    elapsed_seconds: float | None
    duration_seconds: float | None
    warnings: list[str]
    error_message: str | None
    started_at: str | None
    completed_at: str | None
    candidates: list[TrainingCandidateSummaryResponse]


class TrainingRunResultsResponse(BaseModel):
    id: str
    experiment_id: str
    dataset_id: str
    split_id: str
    name: str
    problem_type: str
    status: str
    primary_metric: str
    evaluation_source: str | None
    comparison: dict[str, Any] | None
    warnings: list[str]
    selected_candidate_id: str | None
    candidates: list[TrainingCandidateDetailResponse]
    artifacts: list[TrainingArtifactResponse]


class TrainingCancelResponse(BaseModel):
    id: str
    status: str
    cancel_requested: bool
    message: str
