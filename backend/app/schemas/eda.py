"""Pydantic request and response schemas for Exploratory Data Analysis (EDA) API endpoints."""

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.ml_engine.eda import (
    DEFAULT_CORRELATION_THRESHOLD,
    DEFAULT_IQR_MULTIPLIER,
    DEFAULT_MAX_CORRELATION_COLUMNS,
    DEFAULT_MAX_GROUPS,
    DEFAULT_MAX_PATTERNS,
    DEFAULT_MAX_SCATTER_POINTS,
    DEFAULT_MISSING_MATRIX_ROWS,
    DEFAULT_TOP_CATEGORIES,
    DEFAULT_Z_THRESHOLD,
    MAX_CORRELATION_COLUMNS,
    MAX_GROUPS,
    MAX_HISTOGRAM_BINS,
    MAX_IQR_MULTIPLIER,
    MAX_MISSING_MATRIX_COLUMNS,
    MAX_MISSING_MATRIX_ROWS,
    MAX_PATTERNS,
    MAX_PERCENTILES,
    MAX_SCATTER_POINTS,
    MAX_TOP_CATEGORIES,
    MAX_Z_THRESHOLD,
    MIN_HISTOGRAM_BINS,
    MIN_IQR_MULTIPLIER,
    MIN_TOP_CATEGORIES,
    MIN_Z_THRESHOLD,
)


class _StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class UnivariateRequest(_StrictRequest):
    column: str = Field(..., min_length=1, max_length=256)
    bins: int | None = Field(default=None, ge=MIN_HISTOGRAM_BINS, le=MAX_HISTOGRAM_BINS)
    top_n: int = Field(default=DEFAULT_TOP_CATEGORIES, ge=MIN_TOP_CATEGORIES, le=MAX_TOP_CATEGORIES)
    time_interval: Literal["auto", "day", "week", "month", "year"] = "auto"
    percentiles: list[float] | None = Field(default=None, max_length=MAX_PERCENTILES)

    @field_validator("percentiles")
    @classmethod
    def validate_percentiles(cls, value: list[float] | None) -> list[float] | None:
        if value is None:
            return None
        for p in value:
            if not math.isfinite(p) or p < 0.0 or p > 100.0:
                raise ValueError("Each percentile must be a finite number between 0 and 100.")
        return value


class BivariateRequest(_StrictRequest):
    x_column: str = Field(..., min_length=1, max_length=256)
    y_column: str = Field(..., min_length=1, max_length=256)
    max_points: int = Field(default=DEFAULT_MAX_SCATTER_POINTS, ge=10, le=MAX_SCATTER_POINTS)
    max_groups: int = Field(default=DEFAULT_MAX_GROUPS, ge=2, le=MAX_GROUPS)
    aggregation: Literal["mean", "median", "sum", "min", "max"] = "mean"
    time_interval: Literal["auto", "day", "week", "month", "year"] = "auto"


class CorrelationRequest(_StrictRequest):
    method: Literal["pearson", "spearman"] = "pearson"
    columns: list[str] | None = Field(default=None, max_length=MAX_CORRELATION_COLUMNS)
    threshold: float = Field(default=DEFAULT_CORRELATION_THRESHOLD, ge=0.1, le=0.99)
    max_columns: int = Field(
        default=DEFAULT_MAX_CORRELATION_COLUMNS, ge=2, le=MAX_CORRELATION_COLUMNS
    )


class MissingValuesRequest(_StrictRequest):
    max_matrix_rows: int = Field(
        default=DEFAULT_MISSING_MATRIX_ROWS, ge=1, le=MAX_MISSING_MATRIX_ROWS
    )
    max_matrix_columns: int = Field(
        default=MAX_MISSING_MATRIX_COLUMNS, ge=1, le=MAX_MISSING_MATRIX_COLUMNS
    )
    max_patterns: int = Field(default=DEFAULT_MAX_PATTERNS, ge=1, le=MAX_PATTERNS)


class OutliersRequest(_StrictRequest):
    columns: list[str] | None = Field(default=None, max_length=40)
    method: Literal["iqr", "zscore", "both"] = "both"
    iqr_multiplier: float = Field(
        default=DEFAULT_IQR_MULTIPLIER, ge=MIN_IQR_MULTIPLIER, le=MAX_IQR_MULTIPLIER
    )
    z_threshold: float = Field(default=DEFAULT_Z_THRESHOLD, ge=MIN_Z_THRESHOLD, le=MAX_Z_THRESHOLD)


class TargetExplorationRequest(_StrictRequest):
    target_column: str = Field(..., min_length=1, max_length=256)
    bins: int | None = Field(default=None, ge=MIN_HISTOGRAM_BINS, le=MAX_HISTOGRAM_BINS)
    top_n: int = Field(default=DEFAULT_TOP_CATEGORIES, ge=MIN_TOP_CATEGORIES, le=MAX_TOP_CATEGORIES)


class InsightsRequest(_StrictRequest):
    target_column: str | None = Field(default=None, min_length=1, max_length=256)
    correlation_threshold: float = Field(default=DEFAULT_CORRELATION_THRESHOLD, ge=0.1, le=0.99)
    skewness_threshold: float = Field(default=1.0, ge=0.5, le=10.0)


class EdaExportRequest(_StrictRequest):
    format: Literal["json", "csv"] = "json"
    target_column: str | None = Field(default=None, min_length=1, max_length=256)
    correlation_method: Literal["pearson", "spearman"] = "pearson"
    correlation_threshold: float = Field(default=DEFAULT_CORRELATION_THRESHOLD, ge=0.1, le=0.99)
    iqr_multiplier: float = Field(
        default=DEFAULT_IQR_MULTIPLIER, ge=MIN_IQR_MULTIPLIER, le=MAX_IQR_MULTIPLIER
    )
    z_threshold: float = Field(default=DEFAULT_Z_THRESHOLD, ge=MIN_Z_THRESHOLD, le=MAX_Z_THRESHOLD)


class EdaColumnCatalogItem(BaseModel):
    name: str
    dtype: str
    detected_type: str
    has_mixed_types: bool
    missing_count: int
    missing_percentage: float
    unique_count: int
    is_constant: bool


class EdaOverviewResponse(BaseModel):
    dataset_id: str
    display_name: str
    file_format: str
    file_size_bytes: int
    analyzed_at: str
    row_count: int
    column_count: int
    duplicate_row_count: int
    duplicate_row_percentage: float
    total_missing_cells: int
    total_missing_percentage: float
    type_counts: dict[str, int]
    columns: list[EdaColumnCatalogItem]
    descriptive_statistics: list[dict[str, Any]]
    limits: dict[str, int]
    methodology_notes: list[str]


class EdaEnvelopeResponse(BaseModel):
    dataset_id: str
    display_name: str
    analyzed_at: str
    result: dict[str, Any]
