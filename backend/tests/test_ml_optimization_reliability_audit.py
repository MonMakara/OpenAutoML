"""Step 26 ML reliability & validation boundary audit tests (AML-080)."""

import numpy as np
import pandas as pd

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import (
    ClassImbalanceConfig,
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
    SplitConfig,
)
from app.ml_engine.optimization.common import (
    OptimizationMethod,
    OptimizationProfile,
    PruningStrategy,
    TrialStatus,
)
from app.ml_engine.optimization.config import (
    EarlyStoppingConfig,
    OptimizationRunConfig,
    PruningConfig,
)
from app.ml_engine.optimization.early_stopping import resolve_early_stopping_plan
from app.ml_engine.optimization.pruning import FoldStepPruner
from app.ml_engine.optimization.ranking import rank_optimization_trials
from app.ml_engine.optimization.refit import refit_optimized_trial
from app.ml_engine.optimization.runner import execute_optimization_run
from app.ml_engine.optimization.trial_executor import prepare_optimization_context
from app.ml_engine.training.configuration import TargetTransformConfig


def _cls_frame(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(101)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = (1.5 * x1 - 1.2 * x2 + rng.normal(0, 0.4, n) > 0.3).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "target": y})


def _reg_frame(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(202)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = np.exp(1.0 + 0.4 * x1 - 0.3 * x2 + rng.normal(0, 0.08, n))
    return pd.DataFrame({"x1": x1, "x2": x2, "target": y})


def test_reliability_immutability_reproducibility_leakage_and_dev_only_refit() -> None:
    df_cls = _cls_frame(120)
    df_cls_before = df_cls.copy(deep=True)
    split_manifest = {
        "train_indices": list(range(96)),
        "validation_indices": [],
        "test_indices": list(range(96, 120)),
    }
    exp_cls = ExperimentConfig(
        name="Rel Cls",
        target_column="target",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        selected_features=["x1", "x2"],
        split=SplitConfig(strategy="stratified", test_size=0.2, random_state=42),
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="stratified_kfold", n_splits=3
        ),
        metrics=MetricsConfig(primary_metric="f1"),
        imbalance=ClassImbalanceConfig(strategy="random_oversampling"),
    )
    cfg_cls = OptimizationRunConfig(
        name="Rel Cls Run",
        profile=OptimizationProfile.CUSTOM,
        method=OptimizationMethod.RANDOM_SEARCH,
        model_ids=["logistic_regression"],
        include_default_reference=True,
        include_baseline=True,
        max_trials=5,
        max_trials_per_model=4,
        random_state=77,
    )

    # Reproducibility: two runs with identical seed produce identical params and scores
    run_a = execute_optimization_run(
        df_cls, experiment_config=exp_cls, split_manifest=split_manifest, run_config=cfg_cls
    )
    run_b = execute_optimization_run(
        df_cls, experiment_config=exp_cls, split_manifest=split_manifest, run_config=cfg_cls
    )
    pd.testing.assert_frame_equal(df_cls, df_cls_before)  # Original DataFrame immutable

    assert [t["hyperparameters"] for t in run_a["trials"]] == [
        t["hyperparameters"] for t in run_b["trials"]
    ]
    assert [t["primary_metric_value"] for t in run_a["trials"]] == [
        t["primary_metric_value"] for t in run_b["trials"]
    ]

    # Held-out test corruption invariance with oversampling active
    df_corrupt = df_cls.copy(deep=True)
    df_corrupt.loc[96:, "x1"] = 1e9
    df_corrupt.loc[96:, "target"] = 1 - df_corrupt.loc[96:, "target"]
    run_c = execute_optimization_run(
        df_corrupt, experiment_config=exp_cls, split_manifest=split_manifest, run_config=cfg_cls
    )
    assert [t["primary_metric_value"] for t in run_a["trials"]] == [
        t["primary_metric_value"] for t in run_c["trials"]
    ]

    # Governance notes & importance gating (< 6 completed trials -> available=False)
    ranking = run_a["ranking"]
    assert "selection_bias_note" in ranking and ranking["selection_bias_note"]
    assert "significance_note" in ranking and ranking["significance_note"]
    assert ranking["parameter_importance"]["logistic_regression"]["available"] is False

    # Development-only refit never touches held-out test rows
    best_trial = next(t for t in ranking["ranked_trials"] if t.get("rank") == 1)
    refit = refit_optimized_trial(
        df_cls,
        experiment_config=exp_cls,
        split_manifest=split_manifest,
        model_id=best_trial["model_id"],
        hyperparameters=best_trial["hyperparameters"],
        random_state=cfg_cls.random_state,
        include_validation_in_refit=False,
    )
    assert refit.refit_row_count == 96
    assert refit.held_out_test_row_count == 24
    assert list(refit.refit_partitions_used) == ["train"]


def test_reliability_direction_early_stopping_pruning_and_regression_target_transform() -> None:
    df_reg = _reg_frame(120)
    split_manifest = {
        "train_indices": list(range(96)),
        "validation_indices": [],
        "test_indices": list(range(96, 120)),
    }
    exp_reg = ExperimentConfig(
        name="Rel Reg",
        target_column="target",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1", "x2"],
        split=SplitConfig(strategy="random", test_size=0.2, random_state=42),
        cross_validation=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=3),
        metrics=MetricsConfig(
            primary_metric="rmse", additional_metrics=["mae", "r2"], averaging=None
        ),
    )
    cfg_reg = OptimizationRunConfig(
        name="Rel Reg Grid",
        profile=OptimizationProfile.CUSTOM,
        method=OptimizationMethod.GRID_SEARCH,
        model_ids=["ridge_regressor"],
        search_spaces={"ridge_regressor": {"alpha": {"grid_values": [0.01, 10.0]}}},
        target_transform=TargetTransformConfig(method="log1p"),
        include_default_reference=False,
        include_baseline=True,
        max_trials=5,
        max_trials_per_model=4,
        max_grid_combinations=10,
    )

    # Shared folds verified once
    ctx = prepare_optimization_context(
        df_reg, experiment_config=exp_reg, split_manifest=split_manifest
    )
    assert len(ctx["folds"]) == 3

    res_reg = execute_optimization_run(
        df_reg, experiment_config=exp_reg, split_manifest=split_manifest, run_config=cfg_reg
    )
    assert res_reg["ranking"]["direction"] == "minimize"
    ranked_eligible = [t for t in res_reg["ranking"]["ranked_trials"] if t.get("rank") is not None]
    assert len(ranked_eligible) == 2
    assert ranked_eligible[0]["primary_metric_value"] <= ranked_eligible[1]["primary_metric_value"]

    # Held-out test corruption invariance with log1p target transform
    df_reg_corrupt = df_reg.copy(deep=True)
    df_reg_corrupt.loc[96:, "target"] = -999999.0  # Invalid for log1p — must never be touched!
    res_reg_c = execute_optimization_run(
        df_reg_corrupt, experiment_config=exp_reg, split_manifest=split_manifest, run_config=cfg_reg
    )
    assert res_reg["ranking"]["best_score"] == res_reg_c["ranking"]["best_score"]

    # Early stopping automatically disabled for group and chronological splits
    es_cfg = EarlyStoppingConfig(enabled=True)
    exp_chron = ExperimentConfig(
        name="Chron",
        target_column="target",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1", "x2"],
        split=SplitConfig(strategy="chronological", time_column="x1", test_size=0.2, shuffle=False),
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="time_series_split", n_splits=3, shuffle=False
        ),
        metrics=MetricsConfig(primary_metric="rmse", averaging=None),
    )
    es_plan = resolve_early_stopping_plan(
        "hist_gradient_boosting_regressor",
        es_cfg,
        experiment_config=exp_chron,
        train_fold_row_count=100,
    )
    assert es_plan.active is False

    # Pruning automatically disabled for time_series_split
    pruner = FoldStepPruner(
        PruningConfig(enabled=True, strategy=PruningStrategy.MEDIAN),
        direction="minimize",
        use_cv=True,
        cv_strategy="time_series_split",
        total_folds=3,
    )
    assert pruner.active is False

    # Failed, pruned, NaN, and baseline trials excluded from ranking
    mixed_trials = [
        {
            "trial_number": 1,
            "model_id": "dummy_regressor",
            "display_name": "Dummy",
            "is_baseline": True,
            "status": TrialStatus.COMPLETED.value,
            "eligible_for_ranking": True,
            "primary_metric_value": 5.0,
            "total_duration_seconds": 0.01,
        },
        {
            "trial_number": 2,
            "model_id": "ridge_regressor",
            "display_name": "Ridge",
            "is_baseline": False,
            "status": TrialStatus.PRUNED.value,
            "eligible_for_ranking": False,
            "primary_metric_value": 0.1,
            "total_duration_seconds": 0.01,
        },
        {
            "trial_number": 3,
            "model_id": "ridge_regressor",
            "display_name": "Ridge",
            "is_baseline": False,
            "status": TrialStatus.FAILED.value,
            "eligible_for_ranking": False,
            "primary_metric_value": None,
            "total_duration_seconds": 0.01,
        },
        {
            "trial_number": 4,
            "model_id": "ridge_regressor",
            "display_name": "Ridge",
            "is_baseline": False,
            "status": TrialStatus.COMPLETED.value,
            "eligible_for_ranking": True,
            "primary_metric_value": float("nan"),
            "total_duration_seconds": 0.01,
        },
        {
            "trial_number": 5,
            "model_id": "ridge_regressor",
            "display_name": "Ridge",
            "is_baseline": False,
            "status": TrialStatus.COMPLETED.value,
            "eligible_for_ranking": True,
            "primary_metric_value": 0.42,
            "total_duration_seconds": 0.02,
        },
    ]
    ranked = rank_optimization_trials(mixed_trials, primary_metric="rmse")
    assert ranked["eligible_count"] == 1
    assert ranked["best_trial_number"] == 5
