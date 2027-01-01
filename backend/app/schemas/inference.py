"""Pydantic v2 request schemas for Milestone 13 local prediction & model export APIs (Steps 9 & 22)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class SinglePredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, Any] = Field(description="Mapping of original feature names to values.")
    extra_columns_policy: Literal["reject_unknown", "ignore_extra"] = "reject_unknown"
    decision_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    retain_raw_inputs: bool = False
    record_history: bool = True
    allow_archived: bool = False


class RegisteredModelPredictRequest(SinglePredictionRequest):
    version_number: int | None = Field(default=None, ge=1)


class ExplainPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, Any]
    method: Literal["auto", "shap", "lime", "linear", "perturbation"] = "auto"
    target_class: str | None = Field(default=None, max_length=140)
    extra_columns_policy: Literal["reject_unknown", "ignore_extra"] = "reject_unknown"
    allow_archived: bool = False


class ModelExportCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    export_format: Literal["openautoml_package", "python_pipeline", "onnx", "metadata_only"] = (
        "openautoml_package"
    )
    background: bool = False
    allow_archived: bool = False
