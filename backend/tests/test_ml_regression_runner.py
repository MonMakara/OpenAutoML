"""Tests for Milestone 7 Step 12: multi-model regression runner profiles, isolation & dispatch."""

import numpy as np
import pandas as pd

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import (
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
    SplitConfig,
)
from app.ml_engine.training.common import CandidateStatus, TrainingProfile, TrainingRunStatus
from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TargetTransformConfig,
    TrainingRunConfig,
)
from app.ml_engine.training.runner import (
    execute_regression_training_run,
    execute_training_run,
)


def _make_reg_df(n: int = 90, seed: int = 19) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0.0, 5.0, n)
    x2 = rng.normal(1.0, 2.0, n)
    cat = rng.choice(["low", "mid", "high"], size=n)
    y = 3.0 * x1 - 0.8 * x2 + np.where(cat == "high", 5.0, 0.0) + 12.0 + rng.normal(0, 0.5, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "price": y})


def _make_manifest_cv(n: int = 90) -> dict[str, list[int]]:
    return {
        "train_indices": list(range(0, 72)),
        "validation_indices": [],
        "test_indices": list(range(72, n)),
    }


def _make_manifest_3way(n: int = 90) -> dict[str, list[int]]:
    return {
        "train_indices": list(range(0, 54)),
        "validation_indices": list(range(54, 72)),
        "test_indices": list(range(72, n)),
    }


def test_regression_fast_profile_runs_with_baseline_and_unified_dispatcher() -> None:
    df = _make_reg_df(90)
    manifest = _make_manifest_cv(90)
    exp = ExperimentConfig(
        name="Fast Reg",
        target_column="price",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1", "x2", "cat"],
        cross_validation=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=3),
        metrics=MetricsConfig(
            primary_metric="rmse", additional_metrics=["mae", "r2"], averaging=None
        ),
    )
    run_cfg = TrainingRunConfig(
        name="Fast Regression Run",
        profile=TrainingProfile.FAST,
        include_baseline=True,
        baseline_strategy="mean",
    )

    events: list[str] = []
    res = execute_training_run(
        df,
        experiment_config=exp,
        split_manifest=manifest,
        run_config=run_cfg,
        progress_callback=lambda ev: events.append(str(ev.get("candidate_event"))),
    )
    assert res["status"] == TrainingRunStatus.COMPLETED.value
    assert res["primary_metric"] == "rmse"
    assert res["completed_candidates"] == res["total_candidates"]
    assert res["completed_candidates"] >= 4
    assert any(c["is_baseline"] and c["model_id"] == "dummy_regressor" for c in res["candidates"])
    assert "started" in events and "completed" in events


def test_regression_holdout_validation_mode_and_partial_failure_isolation() -> None:
    df = _make_reg_df(90)
    # Introduce negative targets so log transform fails on non-baseline while baseline succeeds
    df["price"] = df["price"] - 20.0
    manifest = _make_manifest_3way(90)
    exp = ExperimentConfig(
        name="Holdout Partial Fail",
        target_column="price",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1", "x2", "cat"],
        split=SplitConfig(
            mode="train_validation_test",
            strategy="random",
            train_size=0.6,
            validation_size=0.2,
            test_size=0.2,
        ),
        cross_validation=CrossValidationConfig(enabled=False, strategy="kfold", n_splits=3),
        metrics=MetricsConfig(primary_metric="mae", additional_metrics=["rmse"], averaging=None),
    )
    run_cfg = TrainingRunConfig(
        name="Log Fail Isolation",
        profile=TrainingProfile.CUSTOM,
        include_baseline=True,
        baseline_strategy="median",
        target_transform=TargetTransformConfig(method="log"),
        candidates=[CandidateModelConfig(model_id="ridge_regressor")],
    )
    res = execute_regression_training_run(
        df,
        experiment_config=exp,
        split_manifest=manifest,
        run_config=run_cfg,
    )
    assert res["status"] == TrainingRunStatus.PARTIALLY_COMPLETED.value
    assert res["completed_candidates"] == 1
    assert res["failed_candidates"] == 1
    by_id = {c["model_id"]: c for c in res["candidates"]}
    assert by_id["dummy_regressor"]["status"] == CandidateStatus.COMPLETED.value
    assert by_id["ridge_regressor"]["status"] == CandidateStatus.FAILED.value


def test_regression_runner_cancellation() -> None:
    df = _make_reg_df(90)
    manifest = _make_manifest_cv(90)
    exp = ExperimentConfig(
        name="Cancel Reg",
        target_column="price",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1", "x2"],
        cross_validation=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=3),
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=[], averaging=None),
    )
    run_cfg = TrainingRunConfig(
        name="Cancel Run",
        profile=TrainingProfile.CUSTOM,
        include_baseline=True,
        baseline_strategy="mean",
        candidates=[
            CandidateModelConfig(model_id="linear_regression"),
            CandidateModelConfig(model_id="ridge_regressor"),
        ],
    )
    calls = {"count": 0}

    def cancel_soon() -> bool:
        calls["count"] += 1
        return calls["count"] > 2

    res = execute_regression_training_run(
        df,
        experiment_config=exp,
        split_manifest=manifest,
        run_config=run_cfg,
        cancel_check=cancel_soon,
    )
    assert res["status"] == TrainingRunStatus.CANCELLED.value
    assert any(c["status"] == CandidateStatus.CANCELLED.value for c in res["candidates"])
