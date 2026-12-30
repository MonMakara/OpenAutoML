"""Pydantic v2 request and response schemas for Hyperparameter Optimization REST API."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.ml_engine.optimization.config import OptimizationRunConfig
from app.schemas.common import PaginationMeta


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OptimizationRunSubmitRequest(_StrictModel):
    experiment_id: str = Field(..., min_length=1, max_length=64)
    config: OptimizationRunConfig = Field(default_factory=OptimizationRunConfig)


class OptimizationRefitRequest(_StrictModel):
    trial_id: str = Field(..., min_length=1, max_length=64)
    include_validation_in_refit: bool = False


class OptimizationImportValidateRequest(_StrictModel):
    problem_type: str = Field(..., min_length=1, max_length=32)
    config: OptimizationRunConfig


class OptimizationTrialSummaryResponse(BaseModel):
    id: str
    optimization_run_id: str
    trial_number: int
    model_id: str
    display_name: str
    is_baseline: bool
    is_default_reference: bool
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
    hyperparameters: dict[str, Any]
    pruning_reason: str | None
    error_code: str | None
    error_message: str | None
    fit_duration_seconds: float
    validation_duration_seconds: float
    total_duration_seconds: float
    aggregated_metrics: dict[str, Any]


class OptimizationTrialDetailResponse(OptimizationTrialSummaryResponse):
    effective_hyperparameters: dict[str, Any]
    applied_adjustments: list[str]
    warnings: list[str]
    early_stopping_info: dict[str, Any] | None
    fold_results: list[dict[str, Any]]


class OptimizationArtifactResponse(BaseModel):
    """API-safe internal artifact metadata (never exposes storage_key or OS filesystem paths)."""

    id: str
    optimization_run_id: str
    trial_id: str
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


class OptimizationRunSummaryResponse(BaseModel):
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
    method: str
    primary_metric: str
    direction: str
    evaluation_source: str | None
    status: str
    current_stage: str
    max_trials: int
    completed_trials: int
    failed_trials: int
    pruned_trials: int
    best_trial_id: str | None
    best_score: float | None
    selected_trial_id: str | None
    resumed_count: int
    resume_note: str | None
    duration_seconds: float | None
    started_at: str | None
    completed_at: str | None
    created_at: str
    updated_at: str


class OptimizationRunDetailResponse(OptimizationRunSummaryResponse):
    current_model_id: str | None
    current_trial_number: int
    current_fold: int
    total_folds: int
    cancel_requested: bool
    run_config: dict[str, Any]
    work_estimate: dict[str, Any] | None
    ranking_summary: dict[str, Any] | None
    warnings: list[str]
    error_message: str | None
    artifacts: list[OptimizationArtifactResponse]


class OptimizationRunListResponse(BaseModel):
    items: list[OptimizationRunSummaryResponse]
    pagination: PaginationMeta


class OptimizationTrialListResponse(BaseModel):
    items: list[OptimizationTrialSummaryResponse]
    pagination: PaginationMeta


class OptimizationRunStatusResponse(BaseModel):
    id: str
    experiment_id: str
    name: str
    problem_type: str
    method: str
    primary_metric: str
    direction: str
    status: str
    current_stage: str
    current_model_id: str | None
    current_trial_number: int
    current_fold: int
    total_folds: int
    max_trials: int
    completed_trials: int
    failed_trials: int
    pruned_trials: int
    remaining_trial_budget: int
    best_trial_id: str | None
    best_score: float | None
    resumed_count: int
    resume_note: str | None
    cancel_requested: bool
    elapsed_seconds: float | None
    duration_seconds: float | None
    warnings: list[str]
    error_message: str | None
    started_at: str | None
    completed_at: str | None


class OptimizationRunResultsResponse(BaseModel):
    id: str
    experiment_id: str
    dataset_id: str
    split_id: str
    name: str
    problem_type: str
    method: str
    status: str
    primary_metric: str
    direction: str
    evaluation_source: str | None
    best_trial_id: str | None
    best_score: float | None
    selected_trial_id: str | None
    resumed_count: int
    resume_note: str | None
    ranking: dict[str, Any]
    warnings: list[str]
    trials: list[OptimizationTrialDetailResponse]
    artifacts: list[OptimizationArtifactResponse]


class OptimizationCancelResponse(BaseModel):
    id: str
    status: str
    cancel_requested: bool
    message: str


class OptimizationResumeResponse(BaseModel):
    id: str
    status: str
    resumed_count: int
    resume_note: str
    message: str
