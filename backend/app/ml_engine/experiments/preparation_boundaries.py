"""Leakage-safe pre-split eligibility and post-split training/evaluation boundaries."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.experiments.common import ExperimentCompatibilityError
from app.ml_engine.experiments.target_validation import validate_target_column
from app.ml_engine.preprocessing.config import PreprocessingConfig
from app.ml_engine.preprocessing.pipeline_builder import (
    TabularPreprocessor,
    build_preprocessing_pipeline,
    prepare_training_rows,
)


@dataclass(frozen=True)
class EligibleDatasetView:
    """Non-learning pre-split eligibility view preserving original 0-based row IDs."""

    eligible_row_ids: list[int]
    excluded_rows: list[dict[str, Any]]
    X_eligible: pd.DataFrame
    y_eligible: pd.Series
    groups_eligible: pd.Series | None
    time_eligible: pd.Series | None
    warnings: list[str]


def prepare_eligible_dataset(
    df: pd.DataFrame,
    *,
    target_column: str,
    problem_type: str,
    selected_features: list[str],
    missing_target_policy: str = "error",
    group_column: str | None = None,
    time_column: str | None = None,
) -> EligibleDatasetView:
    """Run strictly non-learning dataset eligibility checks BEFORE splitting.

    - Assigns stable 0-based row positions matching the original dataset file.
    - Never imputes target values or fits feature transformers before splitting.
    - Records every excluded row index and explicit reason.
    """
    target_val = validate_target_column(
        df,
        target_column,
        problem_type,
        missing_target_policy=missing_target_policy,
    )
    if not target_val["valid"]:
        first_msg = target_val["errors"][0]["message"]
        raise ExperimentCompatibilityError(first_msg)

    missing_feats = [c for c in selected_features if c not in df.columns]
    if missing_feats:
        raise ExperimentCompatibilityError(
            f"Selected feature(s) not found in dataset: {', '.join(missing_feats)}."
        )
    if target_column in selected_features:
        raise ExperimentCompatibilityError(
            f"Target column '{target_column}' must not appear in selected input features."
        )

    excluded_by_pos: dict[int, str] = {
        int(item["row_position"]): str(item["reason"]) for item in target_val["excluded_rows"]
    }
    warnings: list[str] = [w["message"] for w in target_val["warnings"]]

    # Check group column eligibility if group splitting is requested.
    if group_column is not None:
        if group_column not in df.columns:
            raise ExperimentCompatibilityError(
                f"Group splitting column '{group_column}' does not exist in dataset."
            )
        missing_grp = np.flatnonzero(df[group_column].isna().to_numpy())
        for pos in missing_grp:
            excluded_by_pos.setdefault(int(pos), "missing_group_value")
        if len(missing_grp) > 0:
            warnings.append(
                f"{len(missing_grp):,} row(s) with missing group values in '{group_column}' "
                "were excluded before group splitting."
            )

    # Check chronological column eligibility if chronological splitting is requested.
    parsed_time: pd.Series | None = None
    if time_column is not None:
        if time_column not in df.columns:
            raise ExperimentCompatibilityError(
                f"Chronological splitting column '{time_column}' does not exist in dataset."
            )
        parsed_time = pd.to_datetime(df[time_column], format="mixed", errors="coerce")
        invalid_ts = np.flatnonzero(parsed_time.isna().to_numpy())
        for pos in invalid_ts:
            excluded_by_pos.setdefault(int(pos), "missing_or_invalid_timestamp")
        if len(invalid_ts) > 0:
            warnings.append(
                f"{len(invalid_ts):,} row(s) with missing or unparseable timestamps in "
                f"'{time_column}' were excluded before chronological splitting."
            )

    n_rows = int(len(df))
    eligible_ids = [pos for pos in range(n_rows) if pos not in excluded_by_pos]
    excluded_rows = [
        {"row_position": pos, "reason": excluded_by_pos[pos]}
        for pos in sorted(excluded_by_pos.keys())
    ]

    if not eligible_ids:
        raise ExperimentCompatibilityError("Zero eligible rows remain after pre-split filtering.")

    X_elig = df.iloc[eligible_ids][list(selected_features)].copy()
    X_elig.index = pd.Index(eligible_ids, name="row_id")

    y_elig = df.iloc[eligible_ids][target_column].copy()
    y_elig.index = pd.Index(eligible_ids, name="row_id")

    groups_elig: pd.Series | None = None
    if group_column is not None:
        groups_elig = df.iloc[eligible_ids][group_column].copy()
        groups_elig.index = pd.Index(eligible_ids, name="row_id")

    time_elig: pd.Series | None = None
    if parsed_time is not None:
        time_elig = parsed_time.iloc[eligible_ids].copy()
        time_elig.index = pd.Index(eligible_ids, name="row_id")

    # Warn if exact duplicate rows exist across modeling columns without grouping.
    dup_cols = list(dict.fromkeys([*selected_features, target_column]))
    dup_count = int(df.iloc[eligible_ids][dup_cols].duplicated().sum())
    if dup_count > 0 and group_column is None:
        warnings.append(
            f"{dup_count:,} exact duplicate row(s) detected among eligible observations. "
            "Without group splitting or explicit deduplication, identical records could appear "
            "in both training and evaluation partitions."
        )

    return EligibleDatasetView(
        eligible_row_ids=eligible_ids,
        excluded_rows=excluded_rows,
        X_eligible=X_elig,
        y_eligible=y_elig,
        groups_eligible=groups_elig,
        time_eligible=time_elig,
        warnings=warnings,
    )


def fit_preprocessing_on_training_partition(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    preprocessing_config: PreprocessingConfig,
    *,
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, TabularPreprocessor]:
    """Post-split boundary: fit preprocessing ONLY on training partition, transform eval unchanged.

    - Stage A row operations run ONLY on `train_df` (keeping `X_train` and `y_train` aligned).
    - `eval_df` (validation or test) is NEVER refitted and NEVER row-dropped.
    """
    scoped_cfg = preprocessing_config.model_copy(
        deep=True,
        update={"target_column": target_column},
    )
    X_train_prep, y_train_prep, _ = prepare_training_rows(train_df, scoped_cfg)
    if y_train_prep is None:
        raise ExperimentCompatibilityError(
            f"Target column '{target_column}' missing from training partition."
        )

    fitted_pipe = build_preprocessing_pipeline(scoped_cfg).fit(X_train_prep, y_train_prep)
    X_train_out = fitted_pipe.transform(X_train_prep)

    if target_column not in eval_df.columns:
        raise ExperimentCompatibilityError(
            f"Target column '{target_column}' missing from evaluation partition."
        )
    y_eval = eval_df[target_column].copy()
    X_eval = eval_df.drop(columns=[target_column]).copy()
    X_eval_out = fitted_pipe.transform(X_eval)

    return X_train_out, y_train_prep, X_eval_out, y_eval, fitted_pipe
