"""Step 5 tests: Numerical target validation for regression."""

import numpy as np
import pandas as pd
import pytest

from app.ml_engine.training.exceptions import TrainingCompatibilityError
from app.ml_engine.training.regression.target import validate_and_extract_regression_target


def test_valid_numerical_targets_preserve_original_units_and_detect_properties() -> None:
    info = validate_and_extract_regression_target(
        pd.Series([-10.5, 0.0, 25.0, 100.25]), target_column="profit"
    )
    assert info.count == 4
    assert info.has_negative is True
    assert info.has_zero is True
    assert info.is_constant is False
    assert np.allclose(info.values, [-10.5, 0.0, 25.0, 100.25])
    meta = info.to_metadata_dict()
    assert meta["log_domain_valid"] is False
    assert meta["log1p_domain_valid"] is False

    # Extreme range emits advisory warning without altering values.
    ext = validate_and_extract_regression_target([1.0, 2e9, 5e9], target_column="gdp")
    assert any("extreme numerical range" in w.lower() for w in ext.warnings)


def test_reject_invalid_regression_targets() -> None:
    with pytest.raises(TrainingCompatibilityError, match="boolean"):
        validate_and_extract_regression_target(pd.Series([True, False, True]))

    with pytest.raises(TrainingCompatibilityError, match="non-numeric"):
        validate_and_extract_regression_target(pd.Series(["10.0", "bad_str", "20.0"]))

    with pytest.raises(TrainingCompatibilityError, match="missing value"):
        validate_and_extract_regression_target(pd.Series([1.0, np.nan, 3.0]))

    with pytest.raises(TrainingCompatibilityError, match="non-finite"):
        validate_and_extract_regression_target(pd.Series([1.0, np.inf, 3.0]))

    with pytest.raises(TrainingCompatibilityError, match="constant"):
        validate_and_extract_regression_target(pd.Series([5.0, 5.0, 5.0]))
