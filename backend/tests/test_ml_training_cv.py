"""Step 11 tests: Leakage-safe cross-validation execution and deterministic shared folds."""

import numpy as np
import pandas as pd

from app.ml_engine.experiments.config import (
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
    SplitConfig,
)
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.configuration import CandidateModelConfig, validate_candidate_config
from app.ml_engine.training.cross_validation import (
    materialize_cv_folds,
    run_classification_cross_validation,
)


def test_cv_shared_folds_zero_test_leakage_and_reproducibility() -> None:
    rng = np.random.default_rng(101)
    n = 100
    df = pd.DataFrame(
        {
            "x1": rng.normal(0.0, 1.0, size=n),
            "x2": rng.normal(2.0, 3.0, size=n),
            "grp": [f"G{i // 5:02d}" for i in range(n)],
            "y": [int(i % 2) for i in range(n)],
        }
    )
    manifest = {
        "train_indices": list(range(0, 80)),
        "validation_indices": [],
        "test_indices": list(range(80, 100)),
    }

    # Stratified K-Fold
    cfg = ExperimentConfig(
        name="CV Audit",
        target_column="y",
        problem_type="binary_classification",
        selected_features=["x1", "x2"],
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="stratified_kfold", n_splits=4, random_state=42
        ),
        metrics=MetricsConfig(primary_metric="f1"),
    )
    mgr = TargetLabelManager(problem_type="binary_classification").fit(df.iloc[:80]["y"])
    folds = materialize_cv_folds(df, cfg, manifest, mgr)
    assert len(folds) == 4

    lr = validate_candidate_config(
        CandidateModelConfig(model_id="logistic_regression"),
        problem_type="binary_classification",
    )
    res1 = run_classification_cross_validation(
        df, experiment_config=cfg, folds=folds, candidate=lr, label_manager=mgr
    )

    # Corrupt held-out test set with extreme values — CV results must be bit-for-bit identical!
    df_extreme_test = df.copy(deep=True)
    df_extreme_test.loc[80:, "x1"] = 1e9
    df_extreme_test.loc[80:, "x2"] = -1e9
    res2 = run_classification_cross_validation(
        df_extreme_test, experiment_config=cfg, folds=folds, candidate=lr, label_manager=mgr
    )

    assert res1["status"] == "completed"
    assert res1["successful_folds"] == 4 and res1["failed_folds"] == 0
    assert res1["eligible_for_ranking"] is True
    assert res1["primary_metric_value"] == res2["primary_metric_value"]
    assert (
        res1["aggregated_metrics"]["accuracy"]["mean"]
        == res2["aggregated_metrics"]["accuracy"]["mean"]
    )

    # Group K-Fold guarantees zero group overlap per fold
    grp_cfg = ExperimentConfig(
        name="Group CV",
        target_column="y",
        problem_type="binary_classification",
        selected_features=["x1", "x2"],
        split=SplitConfig(strategy="group", group_column="grp"),
        cross_validation=CrossValidationConfig(enabled=True, strategy="group_kfold", n_splits=4),
        metrics=MetricsConfig(primary_metric="accuracy"),
    )
    gfolds = materialize_cv_folds(df, grp_cfg, manifest, mgr)
    for f in gfolds:
        tr_g = set(df.iloc[list(f.train_row_ids)]["grp"])
        va_g = set(df.iloc[list(f.val_row_ids)]["grp"])
        assert not (tr_g & va_g)
