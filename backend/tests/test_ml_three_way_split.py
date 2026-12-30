"""Tests for three-way train-validation-test dataset splitting."""

import pandas as pd
import pytest

from app.ml_engine.experiments.common import SplitInfeasibleError
from app.ml_engine.experiments.config import SplitConfig
from app.ml_engine.experiments.data_splitter import generate_dataset_split
from app.ml_engine.experiments.preparation_boundaries import prepare_eligible_dataset


def test_three_way_random_split_non_overlapping_and_reproducible() -> None:
    df = pd.DataFrame({"x": list(range(100)), "y": [float(i) for i in range(100)]})
    view = prepare_eligible_dataset(
        df, target_column="y", problem_type="regression", selected_features=["x"]
    )
    cfg = SplitConfig(
        mode="train_validation_test",
        strategy="random",
        train_size=0.7,
        validation_size=0.15,
        test_size=0.15,
        random_state=42,
    )

    s1 = generate_dataset_split(view, cfg, problem_type="regression")
    s2 = generate_dataset_split(view, cfg, problem_type="regression")

    assert len(s1.train_indices) == 70
    assert len(s1.validation_indices) == 15
    assert len(s1.test_indices) == 15
    assert set(s1.train_indices).isdisjoint(set(s1.validation_indices))
    assert set(s1.train_indices).isdisjoint(set(s1.test_indices))
    assert set(s1.validation_indices).isdisjoint(set(s1.test_indices))
    assert set(s1.train_indices) | set(s1.validation_indices) | set(s1.test_indices) == set(
        range(100)
    )
    assert s1.train_indices == s2.train_indices
    assert s1.validation_indices == s2.validation_indices
    assert s1.test_indices == s2.test_indices

    # Tiny eligible view with < 3 rows rejected cleanly.
    tiny_view = view.__class__(
        eligible_row_ids=[0, 1],
        excluded_rows=[],
        X_eligible=view.X_eligible.iloc[:2],
        y_eligible=view.y_eligible.iloc[:2],
        groups_eligible=None,
        time_eligible=None,
        warnings=[],
    )
    with pytest.raises(SplitInfeasibleError):
        generate_dataset_split(tiny_view, cfg, problem_type="regression")
