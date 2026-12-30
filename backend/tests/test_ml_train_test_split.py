"""Tests for reproducible two-way train-test dataset splitting."""

import pandas as pd

from app.ml_engine.experiments.config import SplitConfig
from app.ml_engine.experiments.data_splitter import generate_dataset_split
from app.ml_engine.experiments.preparation_boundaries import prepare_eligible_dataset


def test_random_train_test_split_is_reproducible_and_non_overlapping() -> None:
    df = pd.DataFrame(
        {
            "x": list(range(50)),
            "y": [float(i) * 2.0 for i in range(50)],
        }
    )
    view = prepare_eligible_dataset(
        df, target_column="y", problem_type="regression", selected_features=["x"]
    )
    cfg = SplitConfig(
        mode="train_test", strategy="random", train_size=0.8, test_size=0.2, random_state=42
    )

    s1 = generate_dataset_split(view, cfg, problem_type="regression")
    s2 = generate_dataset_split(view, cfg, problem_type="regression")
    s_other = generate_dataset_split(
        view,
        SplitConfig(
            mode="train_test", strategy="random", train_size=0.8, test_size=0.2, random_state=99
        ),
        problem_type="regression",
    )

    assert len(s1.train_indices) == 40
    assert len(s1.test_indices) == 10
    assert s1.validation_indices == []
    assert set(s1.train_indices).isdisjoint(set(s1.test_indices))
    assert set(s1.train_indices) | set(s1.test_indices) == set(range(50))
    assert s1.train_indices == s2.train_indices
    assert s1.test_indices == s2.test_indices
    assert s1.test_indices != s_other.test_indices
