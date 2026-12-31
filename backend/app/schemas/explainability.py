"""Pydantic v2 request and response schemas for Explainable AI (XAI) APIs."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.ml_engine.explainability.common import (
    DEFAULT_BACKGROUND_SAMPLE_SIZE,
    DEFAULT_EXPLANATION_SAMPLE_SIZE,
    DEFAULT_ICE_CURVES,
    DEFAULT_LIME_NUM_SAMPLES,
    DEFAULT_PDP_GRID_RESOLUTION,
    DEFAULT_PERMUTATION_REPEATS,
    MAX_BACKGROUND_SAMPLE_SIZE,
    MAX_EXPLANATION_SAMPLE_SIZE,
    MAX_ICE_CURVES,
    MAX_LIME_NUM_SAMPLES,
    MAX_PDP_GRID_RESOLUTION,
    MAX_PERMUTATION_REPEATS,
)
from app.schemas.common import PaginationMeta


class ExplainabilityRunCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    artifact_id: str | None = Field(default=None, min_length=1, max_length=64)
    artifact_source: Literal["training", "optimization"] = "training"
    evaluation_id: str | None = Field(default=None, min_length=1, max_length=64)
    methods: list[
        Literal[
            "native_importance",
            "linear_coefficients",
            "permutation_importance",
            "shap",
            "partial_dependence",
            "ice",
        ]
    ] = Field(default_factory=lambda: ["permutation_importance"])
    background_partition: Literal["train", "validation", "train_validation"] = "train"
    explain_partition: Literal["train", "validation", "train_validation"] = "validation"
    background_sample_size: int = Field(
        default=DEFAULT_BACKGROUND_SAMPLE_SIZE, ge=1, le=MAX_BACKGROUND_SAMPLE_SIZE
    )
    explain_sample_size: int = Field(
        default=DEFAULT_EXPLANATION_SAMPLE_SIZE, ge=1, le=MAX_EXPLANATION_SAMPLE_SIZE
    )
    random_state: int = Field(default=42, ge=0, le=2_147_483_647)
    target_class: str | None = Field(default=None, max_length=128)
    permutation_metric: str | None = Field(default=None, max_length=64)
    permutation_repeats: int = Field(
        default=DEFAULT_PERMUTATION_REPEATS, ge=1, le=MAX_PERMUTATION_REPEATS
    )
    pdp_features: list[str] = Field(default_factory=list, max_length=2)
    pdp_grid_resolution: int = Field(
        default=DEFAULT_PDP_GRID_RESOLUTION, ge=2, le=MAX_PDP_GRID_RESOLUTION
    )
    ice_feature: str | None = Field(default=None, max_length=256)
    ice_max_curves: int = Field(default=DEFAULT_ICE_CURVES, ge=1, le=MAX_ICE_CURVES)
    ice_centered: bool = False
    shap_dependence_feature: str | None = Field(default=None, max_length=256)
    background: bool = False


class LocalExplanationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    artifact_id: str | None = Field(default=None, min_length=1, max_length=64)
    artifact_source: Literal["training", "optimization"] = "training"
    evaluation_id: str | None = Field(default=None, min_length=1, max_length=64)
    row_index: int | None = Field(default=None, ge=0)
    feature_values: dict[str, Any] | None = None
    method: Literal["auto", "shap", "linear_contribution", "local_marginal_sensitivity", "lime"] = (
        "auto"
    )
    background_partition: Literal["train", "validation", "train_validation"] = "train"
    background_sample_size: int = Field(
        default=DEFAULT_BACKGROUND_SAMPLE_SIZE, ge=1, le=MAX_BACKGROUND_SAMPLE_SIZE
    )
    target_class: str | None = Field(default=None, max_length=128)
    lime_num_features: int = Field(default=10, ge=1, le=50)
    lime_num_samples: int = Field(default=DEFAULT_LIME_NUM_SAMPLES, ge=50, le=MAX_LIME_NUM_SAMPLES)
    random_state: int = Field(default=42, ge=0, le=2_147_483_647)


class ExplainabilityRunSummaryResponse(BaseModel):
    run_id: str
    artifact_id: str
    artifact_source: str
    evaluation_id: str | None = None
    evaluation_context: dict[str, Any] | None = None
    model_id: str
    model_display_name: str
    problem_type: str
    dataset_id: str
    experiment_id: str
    split_id: str
    status: str
    requested_methods: list[str]
    available_sections: list[str]
    data_selection: dict[str, Any]
    feature_lineage: list[dict[str, Any]] = Field(default_factory=list)
    insights: list[dict[str, Any]]
    warnings: list[str]
    error_message: str | None = None
    duration_seconds: float | None = None
    dependency_versions: dict[str, str] = Field(default_factory=dict)
    non_causal_disclaimer: str
    created_at: str


class ExplainabilityRunListResponse(BaseModel):
    items: list[ExplainabilityRunSummaryResponse]
    pagination: PaginationMeta
