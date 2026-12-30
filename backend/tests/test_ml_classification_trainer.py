"""Step 10 tests: Single-candidate classification trainer (binary, multiclass, failure handling)."""

import numpy as np
import pandas as pd

from app.ml_engine.experiments.config import (
    ClassImbalanceConfig,
    ExperimentConfig,
    MetricsConfig,
    SplitConfig,
)
from app.ml_engine.training.classification.trainer import train_single_classification_candidate
from app.ml_engine.training.common import CandidateStatus, EvaluationSource
from app.ml_engine.training.configuration import CandidateModelConfig, validate_candidate_config


def test_trainer_binary_and_multiclass_with_validation_partition() -> None:
    rng = np.random.default_rng(11)
    n = 90
    df = pd.DataFrame(
        {
            "x1": rng.normal(0.0, 1.0, size=n),
            "x2": rng.normal(5.0, 2.0, size=n),
            "cat": ["a", "b", "c"] * (n // 3),
            "y_bin": ["yes" if i % 2 == 0 else "no" for i in range(n)],
            "y_multi": ["low", "mid", "high"] * (n // 3),
        }
    )
    df_before = df.copy(deep=True)
    manifest = {
        "train_indices": list(range(0, 60)),
        "validation_indices": list(range(60, 75)),
        "test_indices": list(range(75, 90)),
    }

    # Binary
    bin_cfg = ExperimentConfig(
        name="Binary Exp",
        target_column="y_bin",
        problem_type="binary_classification",
        selected_features=["x1", "x2", "cat"],
        split=SplitConfig(
            mode="train_validation_test",
            strategy="stratified",
            train_size=0.67,
            validation_size=0.17,
            test_size=0.16,
        ),
        metrics=MetricsConfig(primary_metric="f1", averaging="binary", positive_label="yes"),
    )
    rf = validate_candidate_config(
        CandidateModelConfig(
            model_id="random_forest_classifier", hyperparameters={"n_estimators": 20}
        ),
        problem_type="binary_classification",
    )
    out_bin = train_single_classification_candidate(
        df,
        experiment_config=bin_cfg,
        split_manifest=manifest,
        candidate=rf,
        preserve_fitted_pipeline=True,
    )
    assert out_bin.status == CandidateStatus.COMPLETED.value
    assert out_bin.evaluation_source == EvaluationSource.VALIDATION_PARTITION.value
    assert out_bin.primary_metric_value is not None
    assert out_bin.fitted_pipeline is not None
    assert out_bin.label_mapping["positive_label"] == "yes"

    # Multiclass
    multi_cfg = ExperimentConfig(
        name="Multi Exp",
        target_column="y_multi",
        problem_type="multiclass_classification",
        selected_features=["x1", "x2"],
        split=SplitConfig(
            mode="train_validation_test",
            strategy="stratified",
            train_size=0.67,
            validation_size=0.17,
            test_size=0.16,
        ),
        metrics=MetricsConfig(primary_metric="accuracy", averaging="macro"),
    )
    lr = validate_candidate_config(
        CandidateModelConfig(model_id="logistic_regression"),
        problem_type="multiclass_classification",
    )
    out_multi = train_single_classification_candidate(
        df, experiment_config=multi_cfg, split_manifest=manifest, candidate=lr
    )
    assert out_multi.status == CandidateStatus.COMPLETED.value
    assert out_multi.primary_metric_value is not None
    assert set(out_multi.metrics["per_class"].keys()) == {"high", "low", "mid"}

    # Original DataFrame strictly untouched.
    pd.testing.assert_frame_equal(df, df_before)


def test_trainer_captures_incompatible_imbalance_failure_gracefully() -> None:
    df = pd.DataFrame(
        {
            "x1": np.arange(30, dtype=float),
            "cat": ["a", "b"] * 15,
            "y": [1 if i % 4 == 0 else 0 for i in range(30)],
        }
    )
    manifest = {"train_indices": list(range(0, 20)), "validation_indices": list(range(20, 25))}
    cfg = ExperimentConfig(
        name="SMOTE Cat Fail",
        target_column="y",
        problem_type="binary_classification",
        selected_features=["x1", "cat"],
        imbalance=ClassImbalanceConfig(strategy="smote", k_neighbors=3),
    )
    cand = validate_candidate_config(
        CandidateModelConfig(model_id="logistic_regression"),
        problem_type="binary_classification",
    )
    out = train_single_classification_candidate(
        df, experiment_config=cfg, split_manifest=manifest, candidate=cand
    )
    assert out.status == CandidateStatus.FAILED.value
    assert out.error_code == "TrainingCompatibilityError"
    assert "categorical" in (out.error_message or "").lower()
