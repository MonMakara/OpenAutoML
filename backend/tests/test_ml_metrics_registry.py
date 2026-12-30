"""Tests for the task-aware evaluation metrics registry and configuration validator."""

import pandas as pd

from app.ml_engine.experiments.config import MetricsConfig
from app.ml_engine.experiments.metrics_registry import (
    METRICS_REGISTRY,
    list_metrics_for_problem_type,
    validate_metrics_config,
)


def test_metrics_registry_contains_all_required_classification_and_regression_metrics() -> None:
    cls_ids = {m["id"] for m in list_metrics_for_problem_type("binary_classification")}
    assert {
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "log_loss",
        "mcc",
        "cohen_kappa",
    }.issubset(cls_ids)

    reg_ids = {m["id"] for m in list_metrics_for_problem_type("regression")}
    assert {
        "mae",
        "mse",
        "rmse",
        "r2",
        "mape",
        "median_ae",
        "explained_variance",
        "smape",
        "msle",
        "rmsle",
    }.issubset(reg_ids)
    assert len(METRICS_REGISTRY) == 20


def test_metrics_validation_enforces_task_compatibility_and_domain_warnings() -> None:
    # Regression metric on binary classification fails.
    bad = validate_metrics_config(
        MetricsConfig(primary_metric="rmse"),
        problem_type="binary_classification",
    )
    assert bad["valid"] is False
    assert any(e["code"] == "METRIC_INCOMPATIBLE_WITH_TASK" for e in bad["errors"])

    # Binary averaging on multiclass fails.
    bad_avg = validate_metrics_config(
        MetricsConfig(primary_metric="f1", averaging="binary"),
        problem_type="multiclass_classification",
    )
    assert bad_avg["valid"] is False

    # Accuracy on imbalanced dataset warns; valid positive label passes.
    y_bin = pd.Series(["no"] * 18 + ["yes"] * 2)
    warn_acc = validate_metrics_config(
        MetricsConfig(primary_metric="accuracy", positive_label="yes"),
        problem_type="binary_classification",
        y_series=y_bin,
        is_imbalanced=True,
    )
    assert warn_acc["valid"] is True
    assert any(w["code"] == "ACCURACY_ON_IMBALANCED_TARGET" for w in warn_acc["warnings"])

    # MAPE with zero target warns cleanly.
    y_reg = pd.Series([0.0, 10.0, 20.0])
    warn_mape = validate_metrics_config(
        MetricsConfig(primary_metric="mape"),
        problem_type="regression",
        y_series=y_reg,
    )
    assert warn_mape["valid"] is True
    assert any(w["code"] == "MAPE_ZERO_OR_NEAR_ZERO_TARGET" for w in warn_mape["warnings"])
