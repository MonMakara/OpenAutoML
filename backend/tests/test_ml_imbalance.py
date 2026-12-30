"""Tests for read-only class imbalance diagnostics and strategy validation."""

import pandas as pd

from app.ml_engine.experiments.config import ClassImbalanceConfig
from app.ml_engine.experiments.imbalance import validate_imbalance_config


def test_imbalance_validation_for_classification_smote_and_regression() -> None:
    df = pd.DataFrame({"x": list(range(20)), "y": ["no"] * 17 + ["yes"] * 3})
    snap = df.copy(deep=True)

    # Regression rejects non-none strategy.
    reg_bad = validate_imbalance_config(
        ClassImbalanceConfig(strategy="class_weight"),
        problem_type="regression",
    )
    assert reg_bad["valid"] is False

    # SMOTE with k_neighbors=5 fails when minority count is 3.
    smote_bad = validate_imbalance_config(
        ClassImbalanceConfig(strategy="smote", k_neighbors=5),
        problem_type="binary_classification",
        df=df,
        target_column="y",
    )
    assert smote_bad["valid"] is False
    assert any(e["code"] == "SMOTE_INSUFFICIENT_MINORITY_SAMPLES" for e in smote_bad["errors"])

    # SMOTE with k_neighbors=2 passes and warns about categoricals/compute.
    smote_ok = validate_imbalance_config(
        ClassImbalanceConfig(strategy="smote", k_neighbors=2),
        problem_type="binary_classification",
        df=df,
        target_column="y",
        has_unencoded_categoricals=True,
    )
    assert smote_ok["valid"] is True
    assert smote_ok["target_imbalance"]["imbalance_level"] == "severe"
    assert any(w["code"] == "SMOTE_REQUIRES_ENCODED_FEATURES" for w in smote_ok["warnings"])

    # Original DataFrame never resampled or mutated.
    pd.testing.assert_frame_equal(df, snap)
