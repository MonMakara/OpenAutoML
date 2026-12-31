"""Pydantic v2 request and response schemas for Model Evaluation REST API (Step 22 / AML-090)."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.ml_engine.evaluation.common import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    MAX_BOOTSTRAP_SAMPLES,
    CalibrationMethod,
    EvaluationSourceType,
)
from app.schemas.common import PaginationMeta


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvaluationSubmitRequest(_StrictModel):
    name: str | None = Field(default=None, min_length=1, max_length=140)
    artifact_id: str = Field(..., min_length=1, max_length=64)
    artifact_source: Literal["training", "optimization"] = "training"
    evaluation_source: EvaluationSourceType = EvaluationSourceType.HELD_OUT_TEST
    confirmed_final_evaluation: bool = False
    decision_threshold: float | None = Field(default=None)
    threshold_score_type: Literal["probability", "decision_score"] = "probability"
    calibration_method: CalibrationMethod = CalibrationMethod.NONE
    averaging: Literal["binary", "macro", "micro", "weighted"] | None = None
    include_bootstrap_ci: bool = True
    bootstrap_samples: int = Field(
        default=DEFAULT_BOOTSTRAP_SAMPLES, ge=50, le=MAX_BOOTSTRAP_SAMPLES
    )
    random_state: int = Field(default=42, ge=0, le=2_147_483_647)


class EvaluationCompareRequest(_StrictModel):
    training_run_ids: list[str] = Field(default_factory=list, max_length=20)
    optimization_run_ids: list[str] = Field(default_factory=list, max_length=20)
    evaluation_ids: list[str] = Field(default_factory=list, max_length=20)
    rank_by_metric: str | None = Field(default=None, max_length=64)
    sort_mode: Literal["metric", "variability", "training_time", "inference_time"] = "metric"


class EvaluationSummaryResponse(BaseModel):
    """API-safe evaluation summary (never exposes internal storage keys or OS paths)."""

    id: str
    experiment_id: str
    experiment_name: str | None
    snapshot_id: str | None
    dataset_id: str
    dataset_name: str | None
    dataset_checksum: str
    split_id: str
    training_run_id: str | None
    optimization_run_id: str | None
    candidate_or_trial_id: str | None
    artifact_id: str | None
    artifact_source: str | None
    model_id: str
    display_name: str
    name: str
    problem_type: str
    evaluation_source: str
    primary_metric: str
    primary_metric_value: float | None
    status: str
    is_immutable: bool
    evaluation_config_version: str
    n_observations: int
    unique_observations: int
    duration_seconds: float | None
    started_at: str | None
    completed_at: str | None
    created_at: str
    updated_at: str
    reused_existing: bool = False


class EvaluationDetailResponse(EvaluationSummaryResponse):
    evaluation_config: dict[str, Any]
    threshold_config: dict[str, Any] | None
    calibration_config: dict[str, Any] | None
    metrics_summary: dict[str, Any] | None
    diagnostics_summary: dict[str, Any] | None
    insights: list[dict[str, Any]]
    test_reuse_summary: dict[str, Any] | None
    software_versions: dict[str, Any]
    warnings: list[str]
    error_message: str | None


class EvaluationListResponse(BaseModel):
    items: list[EvaluationSummaryResponse]
    pagination: PaginationMeta


class EvaluationStatusResponse(BaseModel):
    id: str
    experiment_id: str
    name: str
    problem_type: str
    evaluation_source: str
    status: str
    is_immutable: bool
    primary_metric: str
    primary_metric_value: float | None
    n_observations: int
    cancel_requested: bool
    duration_seconds: float | None
    warnings: list[str]
    error_message: str | None
    started_at: str | None
    completed_at: str | None


class EvaluationCancelResponse(BaseModel):
    id: str
    status: str
    cancel_requested: bool
    message: str
