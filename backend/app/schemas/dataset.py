"""Schemas for dataset preview and dataset analysis responses."""

from typing import Any, Literal

from pydantic import BaseModel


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
    """First N rows of a dataset in JSON-friendly format."""

    columns: list[str]
    rows: list[dict[str, Any]]
    total_rows: int
    preview_rows: int
