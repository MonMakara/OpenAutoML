"""Tests for Milestone 7 Step 11: regression cross-validation (leakage, groups, chronology, guards)."""

import numpy as np
import pandas as pd
import pytest

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import (
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
    SplitConfig,
)
from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TargetTransformConfig,
    validate_candidate_config,
)
from app.ml_engine.training.cross_validation import (
    materialize_cv_folds,
    run_regression_cross_validation,
)
from app.ml_engine.training.exceptions import TrainingCompatibilityError


def _make_reg_df(n: int = 80, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 2.0, n)
    x2 = rng.uniform(-5.0, 5.0, n)
    y = 2.5 * x1 - 1.2 * x2 + 10.0 + rng.normal(0.0, 0.4, n)
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "group_id": [f"g{i // 8}" for i in range(n)],
            "ts": pd.date_range("2025-01-01", periods=n, freq="D"),
            "target": y,
        }
    )


def _make_manifest(n: int = 80, train_end: int = 64) -> dict[str, list[int]]:
    return {
        "train_indices": list(range(0, train_end)),
        "validation_indices": [],
        "test_indices": list(range(train_end, n)),
    }


def _make_exp(
    *,
    split_cfg: SplitConfig,
    cv_cfg: CrossValidationConfig,
    primary_metric: str = "rmse",
) -> ExperimentConfig:
    return ExperimentConfig(
        name="reg_cv_exp",
        target_column="target",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1", "x2"],
        split=split_cfg,
        cross_validation=cv_cfg,
        metrics=MetricsConfig(
            primary_metric=primary_metric, additional_metrics=["mae", "r2"], averaging=None
        ),
    )


def test_regression_kfold_cv_shares_folds_zero_test_leakage_and_aggregates_metrics() -> None:
    df = _make_reg_df(80)
    manifest = _make_manifest(80, 64)
    exp = _make_exp(
        split_cfg=SplitConfig(
            strategy="random", mode="train_test", train_size=0.8, test_size=0.2, random_state=42
        ),
        cv_cfg=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=4, random_state=42),
    )
    folds = materialize_cv_folds(df, exp, manifest)
    assert len(folds) == 4

    test_set = set(manifest["test_indices"])
    for f in folds:
        assert not (set(f.train_row_ids) & test_set)
        assert not (set(f.val_row_ids) & test_set)
        assert not (set(f.train_row_ids) & set(f.val_row_ids))

    cand = validate_candidate_config(
        CandidateModelConfig(model_id="ridge_regressor", hyperparameters={"alpha": 1.0}),
        problem_type="regression",
    )
    res1 = run_regression_cross_validation(
        df,
        experiment_config=exp,
        folds=folds,
        candidate=cand,
        target_transform=TargetTransformConfig(method="standard_scale"),
        collect_oof=True,
    )

    # Corrupt held-out test set heavily — CV metrics must remain bit-for-bit identical
    df_corrupt = df.copy(deep=True)
    df_corrupt.loc[64:, "x1"] = 1e9
    df_corrupt.loc[64:, "target"] = -1e9
    res2 = run_regression_cross_validation(
        df_corrupt,
        experiment_config=exp,
        folds=folds,
        candidate=cand,
        target_transform=TargetTransformConfig(method="standard_scale"),
    )

    assert res1["status"] == "completed"
    assert res1["eligible_for_ranking"] is True
    assert res1["successful_folds"] == 4
    assert res1["failed_folds"] == 0
    assert res1["primary_metric_name"] == "rmse"
    assert res1["primary_metric_value"] is not None
    assert res1["primary_metric_value"] < 1.0
    assert res1["primary_metric_value"] == res2["primary_metric_value"]
    assert res1["aggregated_metrics"]["r2"]["mean"] > 0.95
    assert res1["target_transform_method"] == "standard_scale"
    assert len(res1["_oof_folds"]) == 4
    assert sum(len(f["val_row_ids"]) for f in res1["_oof_folds"]) == 64


def test_regression_cv_rejects_stratified_strategies_without_binning() -> None:
    df = _make_reg_df(60)
    manifest = _make_manifest(60, 48)
    exp = _make_exp(
        split_cfg=SplitConfig(
            strategy="random", mode="train_test", train_size=0.8, test_size=0.2, random_state=42
        ),
        cv_cfg=CrossValidationConfig(
            enabled=True, strategy="stratified_kfold", n_splits=3, random_state=42
        ),
    )
    with pytest.raises(TrainingCompatibilityError, match="never silently binned"):
        materialize_cv_folds(df, exp, manifest)


def test_regression_group_kfold_has_zero_group_overlap_across_folds() -> None:
    df = _make_reg_df(80)
    manifest = _make_manifest(80, 64)
    exp = _make_exp(
        split_cfg=SplitConfig(
            strategy="group",
            mode="train_test",
            train_size=0.8,
            test_size=0.2,
            group_column="group_id",
            random_state=42,
        ),
        cv_cfg=CrossValidationConfig(enabled=True, strategy="group_kfold", n_splits=4),
    )
    folds = materialize_cv_folds(df, exp, manifest)
    assert len(folds) == 4
    for f in folds:
        tr_groups = set(df.iloc[list(f.train_row_ids)]["group_id"])
        va_groups = set(df.iloc[list(f.val_row_ids)]["group_id"])
        assert tr_groups.isdisjoint(va_groups)


def test_regression_time_series_split_preserves_chronological_order() -> None:
    df = _make_reg_df(80)
    manifest = _make_manifest(80, 64)
    exp = _make_exp(
        split_cfg=SplitConfig(
            strategy="chronological",
            mode="train_test",
            train_size=0.8,
            test_size=0.2,
            time_column="ts",
            shuffle=False,
        ),
        cv_cfg=CrossValidationConfig(
            enabled=True, strategy="time_series_split", n_splits=4, shuffle=False
        ),
    )
    folds = materialize_cv_folds(df, exp, manifest)
    assert len(folds) == 4
    for f in folds:
        max_tr_ts = df.iloc[list(f.train_row_ids)]["ts"].max()
        min_va_ts = df.iloc[list(f.val_row_ids)]["ts"].min()
        assert max_tr_ts < min_va_ts


def test_regression_repeated_kfold_and_cancellation() -> None:
    df = _make_reg_df(60)
    manifest = _make_manifest(60, 48)
    exp = _make_exp(
        split_cfg=SplitConfig(
            strategy="random", mode="train_test", train_size=0.8, test_size=0.2, random_state=42
        ),
        cv_cfg=CrossValidationConfig(
            enabled=True, strategy="repeated_kfold", n_splits=3, n_repeats=2, random_state=42
        ),
    )
    folds = materialize_cv_folds(df, exp, manifest)
    assert len(folds) == 6

    cand = validate_candidate_config(
        CandidateModelConfig(model_id="linear_regression"),
        problem_type="regression",
    )
    calls = {"n": 0}

    def cancel_after_one() -> bool:
        calls["n"] += 1
        return calls["n"] > 1

    cancelled = run_regression_cross_validation(
        df,
        experiment_config=exp,
        folds=folds,
        candidate=cand,
        cancel_check=cancel_after_one,
    )
    assert cancelled["status"] == "cancelled"
    assert cancelled["eligible_for_ranking"] is False
    assert cancelled["successful_folds"] == 1
