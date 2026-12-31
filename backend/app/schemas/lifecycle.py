"""Pydantic request schemas for Milestone 12 Experiment Management, Model Registry & Repro APIs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ExperimentArchiveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str = Field(default="", max_length=1000)


class ExperimentMetadataUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(default=None, min_length=1, max_length=140)
    description: str | None = Field(default=None, max_length=4000)
    notes: str | None = Field(default=None, max_length=8000)
    is_pinned: bool | None = None


class BindDatasetVersionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version_id: str = Field(min_length=1, max_length=64)


class HistoricalComparisonRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    training_run_ids: list[str] = Field(default_factory=list, max_length=20)
    optimization_run_ids: list[str] = Field(default_factory=list, max_length=20)
    model_version_ids: list[str] = Field(default_factory=list, max_length=20)


class TagCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tag: str = Field(min_length=1, max_length=64)


class NoteCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(default="", max_length=160)
    content: str = Field(min_length=1, max_length=8000)
    category: Literal[
        "general", "rationale", "preprocessing", "model_config", "observation", "limitation"
    ] = "general"


class RegisteredModelCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=140)
    problem_type: Literal["binary_classification", "multiclass_classification", "regression"]
    target_column: str = Field(min_length=1, max_length=140)
    description: str = Field(default="", max_length=4000)
    initial_artifact_id: str | None = Field(default=None, max_length=64)
    initial_artifact_source: Literal["training", "optimization"] = "training"
    version_description: str = Field(default="", max_length=4000)
    intended_use: str = Field(default="", max_length=4000)
    user_limitations: str = Field(default="", max_length=4000)


class RegisteredModelUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(default=None, min_length=1, max_length=140)
    description: str | None = Field(default=None, max_length=4000)
    is_archived: bool | None = None
    preferred_version_id: str | None = Field(default=None, max_length=64)


class ModelVersionRegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    artifact_id: str = Field(min_length=1, max_length=64)
    artifact_source: Literal["training", "optimization"] = "training"
    description: str = Field(default="", max_length=4000)
    intended_use: str = Field(default="", max_length=4000)
    user_limitations: str = Field(default="", max_length=4000)
    environment_snapshot_id: str | None = Field(default=None, max_length=64)


class ModelVersionLifecycleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_state: Literal["candidate", "validated", "preferred", "archived"]
    reason: str = Field(default="", max_length=1000)
    evidence_evaluation_id: str | None = Field(default=None, max_length=64)


class ModelVersionNotesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intended_use: str | None = Field(default=None, max_length=4000)
    user_limitations: str | None = Field(default=None, max_length=4000)
    description: str | None = Field(default=None, max_length=4000)


class ReproductionPreflightRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference_run_type: Literal["training", "optimization"]
    reference_run_id: str = Field(min_length=1, max_length=64)
    mode: Literal[
        "reproduce_configuration",
        "reproduce_split",
        "reproduce_selected_model",
        "reproduce_optimization_search",
    ] = "reproduce_selected_model"
    candidate_or_trial_id: str | None = Field(default=None, max_length=64)


class ReproductionStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference_run_type: Literal["training", "optimization"]
    reference_run_id: str = Field(min_length=1, max_length=64)
    mode: Literal[
        "reproduce_configuration",
        "reproduce_split",
        "reproduce_selected_model",
        "reproduce_optimization_search",
    ] = "reproduce_selected_model"
    candidate_or_trial_id: str | None = Field(default=None, max_length=64)
    name: str | None = Field(default=None, max_length=140)


class ReproductionVerifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metric_abs_tolerance: float = Field(default=1e-4, ge=0.0, le=1.0)
    fold_abs_tolerance: float = Field(default=1e-3, ge=0.0, le=1.0)


class ExperimentImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    payload_json: str = Field(min_length=2, max_length=524_288)
    target_dataset_id: str | None = Field(default=None, max_length=64)
    confirmed_review: bool = False
    name_override: str | None = Field(default=None, max_length=140)
    filename: str = Field(default="import.json", max_length=160)
