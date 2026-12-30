"""Step 8 tests: Strict leakage-safety invariants across classification & regression optimization."""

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
from app.ml_engine.optimization.config import OptimizationRunConfig
from app.ml_engine.optimization.trial_executor import (
    execute_optimization_trial,
    prepare_optimization_context,
)
from app.ml_engine.training.exceptions import TrainingCompatibilityError


def test_held_out_test_corruption_never_affects_classification_or_regression_trials() -> None:
    rng = np.random.default_rng(808)
    n = 90
    x1 = rng.normal(2.0, 1.5, n)
    x2 = rng.uniform(0.0, 5.0, n)
    x2[4] = np.nan
    x2[33] = np.nan
    cat = rng.choice(["north", "south", "east"], size=n)
    y_cls = np.where((x1 + 0.5 * np.nan_to_num(x2, nan=2.5)) > 3.5, "yes", "no")
    y_reg = np.exp(0.25 * np.nan_to_num(x2, nan=2.5) + 0.1 * x1) + 12.0 + rng.normal(0.0, 0.3, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "y_cls": y_cls, "y_reg": y_reg})
    df_orig = df.copy(deep=True)

    df_corrupt = df.copy(deep=True)
    df_corrupt.loc[72:, "x1"] = 1e9
    df_corrupt.loc[72:, "x2"] = -1e9
    df_corrupt.loc[72:, "y_reg"] = 1e9

    manifest = {
        "train_indices": list(range(72)),
        "validation_indices": [],
        "test_indices": list(range(72, 90)),
    }

    # Classification with training-only random oversampling
    cls_exp = ExperimentConfig(
        name="Leakage Cls",
        target_column="y_cls",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        selected_features=["x1", "x2", "cat"],
        imbalance={"strategy": "random_oversampling"},
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="stratified_kfold", n_splits=3, random_state=42
        ),
        metrics=MetricsConfig(primary_metric="f1", averaging="binary", positive_label="yes"),
    )
    cls_cfg = OptimizationRunConfig(name="Leak Cls Opt", model_ids=["logistic_regression"])
    ctx_c1 = prepare_optimization_context(df, experiment_config=cls_exp, split_manifest=manifest)
    ctx_c2 = prepare_optimization_context(
        df_corrupt, experiment_config=cls_exp, split_manifest=manifest
    )
    t_c1 = execute_optimization_trial(
        df,
        trial_number=1,
        model_id="logistic_regression",
        hyperparameters={"C": 1.5, "solver": "lbfgs"},
        experiment_config=cls_exp,
        split_manifest=manifest,
        context=ctx_c1,
        run_config=cls_cfg,
    )
    t_c2 = execute_optimization_trial(
        df_corrupt,
        trial_number=1,
        model_id="logistic_regression",
        hyperparameters={"C": 1.5, "solver": "lbfgs"},
        experiment_config=cls_exp,
        split_manifest=manifest,
        context=ctx_c2,
        run_config=cls_cfg,
    )
    assert t_c1["primary_metric_value"] == t_c2["primary_metric_value"]
    assert t_c1["aggregated_metrics"] == t_c2["aggregated_metrics"]

    # Regression with log1p training-only target transform
    reg_exp = ExperimentConfig(
        name="Leakage Reg",
        target_column="y_reg",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1", "x2", "cat"],
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="kfold", n_splits=3, random_state=42
        ),
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=["r2"], averaging=None),
    )
    reg_cfg = OptimizationRunConfig(
        name="Leak Reg Opt",
        model_ids=["ridge_regressor"],
        target_transform={"method": "log1p"},
    )
    ctx_r1 = prepare_optimization_context(df, experiment_config=reg_exp, split_manifest=manifest)
    ctx_r2 = prepare_optimization_context(
        df_corrupt, experiment_config=reg_exp, split_manifest=manifest
    )
    t_r1 = execute_optimization_trial(
        df,
        trial_number=1,
        model_id="ridge_regressor",
        hyperparameters={"alpha": 1.0},
        experiment_config=reg_exp,
        split_manifest=manifest,
        context=ctx_r1,
        run_config=reg_cfg,
    )
    t_r2 = execute_optimization_trial(
        df_corrupt,
        trial_number=1,
        model_id="ridge_regressor",
        hyperparameters={"alpha": 1.0},
        experiment_config=reg_exp,
        split_manifest=manifest,
        context=ctx_r2,
        run_config=reg_cfg,
    )
    assert t_r1["primary_metric_value"] == t_r2["primary_metric_value"]
    assert t_r1["aggregated_metrics"] == t_r2["aggregated_metrics"]
    pd.testing.assert_frame_equal(df, df_orig)


def test_optimization_rejects_overlapping_test_and_preserves_group_and_time_boundaries() -> None:
    n = 60
    df = pd.DataFrame(
        {
            "x1": np.linspace(0.0, 10.0, n),
            "grp": [f"G{i // 6}" for i in range(n)],
            "dt": pd.date_range("2025-01-01", periods=n, freq="D"),
            "y": np.linspace(10.0, 40.0, n),
        }
    )
    bad_manifest = {
        "train_indices": list(range(50)),
        "validation_indices": [],
        "test_indices": list(range(48, 60)),
    }
    exp = ExperimentConfig(
        name="Overlap Check",
        target_column="y",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1"],
        cross_validation=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=3),
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=[], averaging=None),
    )
    with pytest.raises(TrainingCompatibilityError, match="overlaps held-out test"):
        prepare_optimization_context(df, experiment_config=exp, split_manifest=bad_manifest)

    good_manifest = {
        "train_indices": list(range(48)),
        "validation_indices": [],
        "test_indices": list(range(48, 60)),
    }
    grp_exp = ExperimentConfig(
        name="Grp Opt",
        target_column="y",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1"],
        split=SplitConfig(strategy="group", group_column="grp"),
        cross_validation=CrossValidationConfig(enabled=True, strategy="group_kfold", n_splits=4),
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=[], averaging=None),
    )
    grp_ctx = prepare_optimization_context(
        df, experiment_config=grp_exp, split_manifest=good_manifest
    )
    for fold in grp_ctx["folds"]:
        assert set(df.iloc[list(fold.train_row_ids)]["grp"]).isdisjoint(
            set(df.iloc[list(fold.val_row_ids)]["grp"])
        )

    ts_exp = ExperimentConfig(
        name="TS Opt",
        target_column="y",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1"],
        split=SplitConfig(strategy="chronological", time_column="dt", shuffle=False),
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="time_series_split", n_splits=4, shuffle=False
        ),
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=[], averaging=None),
    )
    ts_ctx = prepare_optimization_context(
        df, experiment_config=ts_exp, split_manifest=good_manifest
    )
    for fold in ts_ctx["folds"]:
        assert (
            df.iloc[list(fold.train_row_ids)]["dt"].max()
            < df.iloc[list(fold.val_row_ids)]["dt"].min()
        )
