"""Tests for comprehensive ML experiment readiness validation."""

import pandas as pd

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import (
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
    SplitConfig,
)
from app.ml_engine.experiments.experiment_validation import validate_experiment_readiness


def test_readiness_validator_passes_valid_experiment_and_flags_blocking_errors() -> None:
    df = pd.DataFrame(
        {
            "age": [20 + i for i in range(40)],
            "income": [40000 + i * 1000 for i in range(40)],
            "churn": ["no"] * 24 + ["yes"] * 16,
        }
    )

    valid_cfg = ExperimentConfig(
        name="Ready Churn Exp",
        target_column="churn",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        split=SplitConfig(mode="train_test", strategy="stratified", train_size=0.8, test_size=0.2),
        cross_validation=CrossValidationConfig(strategy="stratified_kfold", n_splits=5),
        metrics=MetricsConfig(
            primary_metric="f1", additional_metrics=["roc_auc"], averaging="binary"
        ),
    )
    ok = validate_experiment_readiness(df, valid_cfg)
    assert ok["ready_for_training"] is True
    assert ok["status"] == "ready_for_training"
    assert ok["errors"] == []
    assert ok["estimated_partitions"]["train"] == 32
    assert ok["estimated_partitions"]["test"] == 8

    # Invalid combo: regression metric + target included in selected_features.
    bad_cfg = ExperimentConfig(
        name="Broken Exp",
        target_column="churn",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        selected_features=["age", "churn"],
        metrics=MetricsConfig(primary_metric="rmse"),
    )
    bad = validate_experiment_readiness(df, bad_cfg)
    assert bad["ready_for_training"] is False
    assert bad["status"] == "invalid"
    err_codes = {e["code"] for e in bad["errors"]}
    assert "TARGET_IN_FEATURES" in err_codes
    assert "METRIC_INCOMPATIBLE_WITH_TASK" in err_codes
