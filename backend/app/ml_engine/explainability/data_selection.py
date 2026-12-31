"""Leakage-safe, reproducible explanation and background data selection."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.explainability.artifact_context import ExplainedArtifactContext
from app.ml_engine.explainability.common import (
    DEFAULT_BACKGROUND_SAMPLE_SIZE,
    DEFAULT_EXPLANATION_SAMPLE_SIZE,
    MAX_BACKGROUND_SAMPLE_SIZE,
    MAX_EXPLANATION_SAMPLE_SIZE,
)
from app.ml_engine.explainability.exceptions import (
    ExplainabilityCompatibilityError,
    ExplainabilityDataError,
)

PERMITTED_EXPLANATION_PARTITIONS = frozenset({"train", "validation", "train_validation"})


@dataclass(frozen=True)
class ExplanationDataSelection:
    """Bounded, reproducible reference and explanation datasets (held-out test excluded)."""

    dataset_id: str
    background_X: pd.DataFrame
    background_y: pd.Series | None
    background_partition: str
    background_original_count: int
    background_sample_size: int
    background_sampling_method: str
    explain_X: pd.DataFrame
    explain_y: pd.Series | None
    explain_partition: str
    explain_original_count: int
    explain_sample_size: int
    explain_sampling_method: str
    random_state: int
    held_out_test_excluded: bool = True

    def to_metadata(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "background": {
                "partition": self.background_partition,
                "original_count": self.background_original_count,
                "sample_size": self.background_sample_size,
                "sampling_method": self.background_sampling_method,
            },
            "explanation": {
                "partition": self.explain_partition,
                "original_count": self.explain_original_count,
                "sample_size": self.explain_sample_size,
                "sampling_method": self.explain_sampling_method,
            },
            "random_state": self.random_state,
            "held_out_test_excluded": self.held_out_test_excluded,
        }


def _resolve_partition_indices(
    manifest: dict[str, Any],
    partition: str,
) -> list[int]:
    if partition == "test":
        raise ExplainabilityDataError(
            "Held-out test observations cannot be used for development explanations."
        )
    if partition not in PERMITTED_EXPLANATION_PARTITIONS:
        raise ExplainabilityDataError(
            f"Unsupported explanation partition '{partition}'. "
            f"Allowed: {sorted(PERMITTED_EXPLANATION_PARTITIONS)}."
        )
    train_idx = [int(i) for i in (manifest.get("train_indices") or [])]
    val_idx = [int(i) for i in (manifest.get("validation_indices") or [])]
    test_set = {int(i) for i in (manifest.get("test_indices") or [])}
    if (set(train_idx) & test_set) or (set(val_idx) & test_set):
        raise ExplainabilityDataError(
            "Split manifest contains overlapping development and held-out test indices; "
            "aborted to prevent held-out test leakage."
        )
    if partition == "train":
        return train_idx
    if partition == "validation":
        return val_idx
    return train_idx + val_idx


def _sample_indices(
    indices: list[int],
    *,
    max_size: int,
    random_state: int,
    y_series: pd.Series | None = None,
    stratify: bool = False,
) -> tuple[list[int], str]:
    if len(indices) <= max_size:
        return list(indices), "full_partition"

    rng = np.random.default_rng(random_state)
    if stratify and y_series is not None:
        sub_y = y_series.iloc[indices]
        counts = sub_y.value_counts()
        if len(counts) >= 2 and int(counts.min()) >= 2:
            chosen: list[int] = []
            for label, grp_count in counts.items():
                grp_idx = [idx for idx, val in zip(indices, sub_y, strict=True) if val == label]
                take = max(1, int(round(max_size * (int(grp_count) / len(indices)))))
                take = min(take, len(grp_idx))
                picked = rng.choice(grp_idx, size=take, replace=False).tolist()
                chosen.extend(int(i) for i in picked)
            if len(chosen) > max_size:
                chosen = [int(i) for i in rng.choice(chosen, size=max_size, replace=False).tolist()]
            return sorted(chosen), "stratified_sample"

    picked = rng.choice(indices, size=max_size, replace=False).tolist()
    return sorted(int(i) for i in picked), "random_sample"


def select_explanation_data(
    df: pd.DataFrame,
    ctx: ExplainedArtifactContext,
    manifest: dict[str, Any],
    *,
    background_partition: str = "train",
    explain_partition: str = "validation",
    background_sample_size: int = DEFAULT_BACKGROUND_SAMPLE_SIZE,
    explain_sample_size: int = DEFAULT_EXPLANATION_SAMPLE_SIZE,
    random_state: int = 42,
) -> ExplanationDataSelection:
    """Select bounded, leakage-safe background and explanation samples from permitted partitions."""
    if background_sample_size < 1 or background_sample_size > MAX_BACKGROUND_SAMPLE_SIZE:
        raise ExplainabilityDataError(
            f"background_sample_size must be between 1 and {MAX_BACKGROUND_SAMPLE_SIZE}."
        )
    if explain_sample_size < 1 or explain_sample_size > MAX_EXPLANATION_SAMPLE_SIZE:
        raise ExplainabilityDataError(
            f"explain_sample_size must be between 1 and {MAX_EXPLANATION_SAMPLE_SIZE}."
        )

    bg_pool = _resolve_partition_indices(manifest, background_partition)
    if not bg_pool:
        raise ExplainabilityDataError(
            f"Background partition '{background_partition}' contains no observations."
        )

    resolved_explain_partition = explain_partition
    ex_pool = _resolve_partition_indices(manifest, resolved_explain_partition)
    if not ex_pool and resolved_explain_partition == "validation":
        # 2-way train/test splits have empty validation_indices; fall back to train safely.
        resolved_explain_partition = "train"
        ex_pool = _resolve_partition_indices(manifest, "train")
    if not ex_pool:
        raise ExplainabilityDataError(
            f"Explanation partition '{resolved_explain_partition}' contains no observations."
        )

    target_col = str(
        ctx.target_metadata.get("target_column")
        or (
            ctx.fitted_pipeline.target_column
            if hasattr(ctx.fitted_pipeline, "target_column")
            else ""
        )
    )
    y_all = df[target_col] if target_col and target_col in df.columns else None
    is_cls = ctx.task_family == "classification"

    bg_sampled, bg_method = _sample_indices(
        bg_pool,
        max_size=background_sample_size,
        random_state=random_state,
        y_series=y_all,
        stratify=is_cls,
    )
    ex_sampled, ex_method = _sample_indices(
        ex_pool,
        max_size=explain_sample_size,
        random_state=random_state + 1,
        y_series=y_all,
        stratify=is_cls,
    )

    feature_cols = list(ctx.input_features)
    return ExplanationDataSelection(
        dataset_id=ctx.dataset_id,
        background_X=df.iloc[bg_sampled][feature_cols].copy(),
        background_y=y_all.iloc[bg_sampled].copy() if y_all is not None else None,
        background_partition=background_partition,
        background_original_count=len(bg_pool),
        background_sample_size=len(bg_sampled),
        background_sampling_method=bg_method,
        explain_X=df.iloc[ex_sampled][feature_cols].copy(),
        explain_y=y_all.iloc[ex_sampled].copy() if y_all is not None else None,
        explain_partition=resolved_explain_partition,
        explain_original_count=len(ex_pool),
        explain_sample_size=len(ex_sampled),
        explain_sampling_method=ex_method,
        random_state=random_state,
    )


def select_single_observation(
    df: pd.DataFrame,
    ctx: ExplainedArtifactContext,
    manifest: dict[str, Any],
    *,
    row_index: int,
) -> tuple[pd.DataFrame, str]:
    """Select one permitted development observation by row index (blocks held-out test)."""
    test_set = {int(i) for i in (manifest.get("test_indices") or [])}
    if row_index in test_set:
        raise ExplainabilityDataError(
            f"Row index {row_index} belongs to the held-out test partition and cannot be used "
            "for development explanations."
        )
    train_set = {int(i) for i in (manifest.get("train_indices") or [])}
    val_set = {int(i) for i in (manifest.get("validation_indices") or [])}
    if row_index in val_set:
        partition = "validation"
    elif row_index in train_set:
        partition = "train"
    else:
        raise ExplainabilityDataError(
            f"Row index {row_index} is not in any permitted development partition."
        )
    if row_index < 0 or row_index >= len(df):
        raise ExplainabilityDataError(f"Row index {row_index} is out of dataset bounds.")
    return df.iloc[[row_index]][list(ctx.input_features)].copy(), partition


def validate_manual_observation(
    ctx: ExplainedArtifactContext,
    feature_values: dict[str, Any],
) -> pd.DataFrame:
    """Validate manually supplied feature values against the artifact's input schema."""
    if not isinstance(feature_values, dict) or not feature_values:
        raise ExplainabilityCompatibilityError("feature_values must be a non-empty object.")

    target_col = getattr(ctx.fitted_pipeline, "target_column", None)
    if target_col and target_col in feature_values:
        raise ExplainabilityCompatibilityError(
            f"Target column '{target_col}' must not be supplied in feature_values."
        )

    expected = list(ctx.input_features)
    missing = [col for col in expected if col not in feature_values]
    if missing:
        raise ExplainabilityCompatibilityError(
            f"Missing required input feature(s): {', '.join(missing)}."
        )
    row = {col: [feature_values[col]] for col in expected}
    return pd.DataFrame(row)
