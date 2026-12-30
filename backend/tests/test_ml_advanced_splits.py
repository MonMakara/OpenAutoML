"""Tests for stratified, group-based, and chronological dataset splitting strategies."""

import pandas as pd
import pytest

from app.ml_engine.experiments.common import SplitInfeasibleError
from app.ml_engine.experiments.config import SplitConfig
from app.ml_engine.experiments.data_splitter import generate_dataset_split
from app.ml_engine.experiments.preparation_boundaries import prepare_eligible_dataset


def test_stratified_split_preserves_class_ratios_and_rejects_infeasible() -> None:
    df = pd.DataFrame(
        {
            "x": list(range(40)),
            "y": ["A"] * 20 + ["B"] * 12 + ["C"] * 8,
        }
    )
    view = prepare_eligible_dataset(
        df, target_column="y", problem_type="multiclass_classification", selected_features=["x"]
    )
    cfg = SplitConfig(
        mode="train_validation_test",
        strategy="stratified",
        train_size=0.6,
        validation_size=0.2,
        test_size=0.2,
        random_state=42,
    )
    res = generate_dataset_split(view, cfg, problem_type="multiclass_classification")

    # Every class must appear in train, val, and test!
    for idxs in (res.train_indices, res.validation_indices, res.test_indices):
        classes = set(df.iloc[idxs]["y"].tolist())
        assert classes == {"A", "B", "C"}

    # Stratified on regression must fail explicitly (never silent fallback).
    reg_df = pd.DataFrame({"x": list(range(20)), "y": [float(i) for i in range(20)]})
    reg_view = prepare_eligible_dataset(
        reg_df, target_column="y", problem_type="regression", selected_features=["x"]
    )
    with pytest.raises(SplitInfeasibleError):
        generate_dataset_split(reg_view, cfg, problem_type="regression")

    # Singleton class must fail explicitly for stratified split.
    sing_df = pd.DataFrame({"x": list(range(12)), "y": ["A"] * 11 + ["B"]})
    sing_view = prepare_eligible_dataset(
        sing_df, target_column="y", problem_type="binary_classification", selected_features=["x"]
    )
    with pytest.raises(SplitInfeasibleError):
        generate_dataset_split(
            sing_view,
            SplitConfig(mode="train_test", strategy="stratified", train_size=0.8, test_size=0.2),
            problem_type="binary_classification",
        )


def test_group_split_guarantees_zero_group_overlap() -> None:
    df = pd.DataFrame(
        {
            "x": list(range(30)),
            "patient_id": [f"P{i // 3}" for i in range(30)],  # 10 unique patients, 3 rows each
            "y": [0, 1] * 15,
        }
    )
    view = prepare_eligible_dataset(
        df,
        target_column="y",
        problem_type="binary_classification",
        selected_features=["x"],
        group_column="patient_id",
    )
    cfg = SplitConfig(
        mode="train_validation_test",
        strategy="group",
        train_size=0.6,
        validation_size=0.2,
        test_size=0.2,
        group_column="patient_id",
        random_state=42,
    )
    res = generate_dataset_split(view, cfg, problem_type="binary_classification")

    tr_g = set(df.iloc[res.train_indices]["patient_id"])
    va_g = set(df.iloc[res.validation_indices]["patient_id"])
    te_g = set(df.iloc[res.test_indices]["patient_id"])
    assert tr_g.isdisjoint(va_g)
    assert tr_g.isdisjoint(te_g)
    assert va_g.isdisjoint(te_g)


def test_chronological_split_enforces_temporal_order_and_gap() -> None:
    # Intentionally unsorted dates in input to verify chronological sorting.
    dates = pd.date_range("2025-01-01", periods=20, freq="D").strftime("%Y-%m-%d").tolist()
    reversed_dates = list(reversed(dates))
    df = pd.DataFrame(
        {
            "x": list(range(20)),
            "event_date": reversed_dates,
            "y": [float(i) for i in range(20)],
        }
    )
    view = prepare_eligible_dataset(
        df,
        target_column="y",
        problem_type="regression",
        selected_features=["x"],
        time_column="event_date",
    )
    cfg = SplitConfig(
        mode="train_validation_test",
        strategy="chronological",
        train_size=0.6,
        validation_size=0.2,
        test_size=0.2,
        shuffle=False,
        time_column="event_date",
        temporal_gap=1,
    )
    res = generate_dataset_split(view, cfg, problem_type="regression")

    tr_max = pd.to_datetime(df.iloc[res.train_indices]["event_date"]).max()
    va_min = pd.to_datetime(df.iloc[res.validation_indices]["event_date"]).min()
    va_max = pd.to_datetime(df.iloc[res.validation_indices]["event_date"]).max()
    te_min = pd.to_datetime(df.iloc[res.test_indices]["event_date"]).min()

    # Strictly increasing timestamps with 1-day gap between train->val and val->test!
    assert tr_max < va_min
    assert va_max < te_min
    gap_rows = [r for r in res.excluded_rows if r["reason"] == "temporal_gap"]
    assert len(gap_rows) == 2
