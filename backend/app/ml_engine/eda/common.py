"""Shared constants, column validation, deterministic sampling, and JSON helpers for EDA."""

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.exceptions import DatasetError

# Practical resource bounds for interactive EDA endpoints and chart payloads.
DEFAULT_HISTOGRAM_BINS = 15
MIN_HISTOGRAM_BINS = 2
MAX_HISTOGRAM_BINS = 100

DEFAULT_TOP_CATEGORIES = 15
MIN_TOP_CATEGORIES = 2
MAX_TOP_CATEGORIES = 50

DEFAULT_MAX_GROUPS = 15
MAX_GROUPS = 30

DEFAULT_MAX_SCATTER_POINTS = 1000
MAX_SCATTER_POINTS = 5000

DEFAULT_MAX_CORRELATION_COLUMNS = 25
MAX_CORRELATION_COLUMNS = 40

DEFAULT_MISSING_MATRIX_ROWS = 100
MAX_MISSING_MATRIX_ROWS = 200
MAX_MISSING_MATRIX_COLUMNS = 30

DEFAULT_SAMPLE_SEED = 42


class EDAColumnNotFoundError(DatasetError):
    """Raised when a requested column does not exist in the dataset."""


class EDACompatibilityError(DatasetError):
    """Raised when an analysis operation is incompatible with the selected column types."""


class EDAParameterError(DatasetError):
    """Raised when an EDA parameter falls outside allowed bounds or choices."""


@dataclass(frozen=True)
class SamplingMetadata:
    """Explicit disclosure of whether deterministic sampling was applied."""

    sampled: bool
    original_count: int
    analyzed_count: int
    method: str = "exact"
    seed: int | None = None
    note: str = "Exact calculation over all available valid observations."

    def to_dict(self) -> dict[str, Any]:
        return {
            "sampled": self.sampled,
            "original_count": self.original_count,
            "analyzed_count": self.analyzed_count,
            "method": self.method,
            "seed": self.seed,
            "note": self.note,
        }


def round_or_none(value: Any, digits: int = 4) -> float | None:
    """Convert numeric scalar to a finite rounded Python float, or None if non-finite/missing."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return round(numeric, digits)


def ensure_columns_exist(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Validate that every requested column exists in the DataFrame."""
    available = {str(col) for col in df.columns}
    missing = [col for col in columns if col not in available]
    if missing:
        missing_str = ", ".join(missing)
        raise EDAColumnNotFoundError(f"Column(s) not found in dataset: {missing_str}.")
    return columns


def get_column_series(df: pd.DataFrame, column_name: str) -> pd.Series:
    """Return a single column Series by exact name without mutating the DataFrame."""
    for idx, col in enumerate(df.columns):
        if str(col) == column_name:
            return df.iloc[:, idx]
    raise EDAColumnNotFoundError(f"Column not found in dataset: {column_name}.")


def extract_finite_numeric(series: pd.Series) -> tuple[np.ndarray, int, int]:
    """Return `(finite_values, missing_count, non_finite_count)` for a numeric series."""
    missing_count = int(series.isna().sum())
    non_null = series.dropna()
    if non_null.empty:
        return np.array([], dtype=float), missing_count, 0
    numeric = pd.to_numeric(non_null, errors="coerce").to_numpy(dtype=float)
    valid = numeric[~np.isnan(numeric)]
    finite = valid[np.isfinite(valid)]
    non_finite_count = int(valid.size - finite.size)
    return finite, missing_count, non_finite_count


def deterministic_sample_df(
    df: pd.DataFrame,
    max_rows: int,
    *,
    seed: int = DEFAULT_SAMPLE_SEED,
    reason: str = "visualization payload cap",
) -> tuple[pd.DataFrame, SamplingMetadata]:
    """Return `df` unchanged if within `max_rows`, else a deterministic sorted sample."""
    if max_rows < 1:
        raise EDAParameterError("max_rows must be at least 1.")

    original_count = int(len(df))
    if original_count <= max_rows:
        return df, SamplingMetadata(
            sampled=False,
            original_count=original_count,
            analyzed_count=original_count,
        )

    sampled_df = df.sample(n=max_rows, random_state=seed).sort_index()
    return sampled_df, SamplingMetadata(
        sampled=True,
        original_count=original_count,
        analyzed_count=max_rows,
        method="deterministic_random_sample",
        seed=seed,
        note=(
            f"Deterministically sampled {max_rows:,} of {original_count:,} rows "
            f"(seed={seed}) due to {reason}."
        ),
    )
