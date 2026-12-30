"""Step 9 tests: Baseline classification evaluation using DummyClassifier."""

import numpy as np
import pandas as pd

from app.ml_engine.training.classification.baseline import (
    BASELINE_STRATEGIES_CATALOG,
    evaluate_baseline_on_partition,
)
from app.ml_engine.training.classification.labels import TargetLabelManager


def test_baseline_most_frequent_prior_and_stratified_strategies() -> None:
    assert len(BASELINE_STRATEGIES_CATALOG) == 4
    X_tr = pd.DataFrame({"x": np.arange(40, dtype=float)})
    y_tr = np.array([0] * 36 + [1] * 4)  # 90% majority class
    X_va = pd.DataFrame({"x": np.arange(10, dtype=float)})
    y_va = np.array([0] * 9 + [1] * 1)
    mgr = TargetLabelManager(problem_type="binary_classification").fit([0, 1])

    res_mf = evaluate_baseline_on_partition(
        X_tr,
        y_tr,
        X_va,
        y_va,
        label_manager=mgr,
        selected_features=["x"],
        target_column="y",
        strategy="most_frequent",
    )
    assert res_mf["is_baseline"] is True
    assert np.isclose(res_mf["metrics"]["values"]["accuracy"], 0.9)
    assert np.isclose(res_mf["metrics"]["values"]["f1"], 0.0)  # Majority baseline misses minority!

    res_prior = evaluate_baseline_on_partition(
        X_tr,
        y_tr,
        X_va,
        y_va,
        label_manager=mgr,
        selected_features=["x"],
        target_column="y",
        strategy="prior",
    )
    assert res_prior["metrics"]["values"]["log_loss"] is not None

    res_strat = evaluate_baseline_on_partition(
        X_tr,
        y_tr,
        X_va,
        y_va,
        label_manager=mgr,
        selected_features=["x"],
        target_column="y",
        strategy="stratified",
        random_state=42,
    )
    assert res_strat["metrics"]["values"]["accuracy"] is not None
