"""Tests for dataset split quality analysis across classification, group, and chronological splits."""

import pandas as pd

from app.ml_engine.experiments.config import SplitConfig
from app.ml_engine.experiments.data_splitter import generate_dataset_split
from app.ml_engine.experiments.preparation_boundaries import prepare_eligible_dataset
from app.ml_engine.experiments.split_quality import analyze_split_quality


def test_split_quality_classification_group_and_chronological() -> None:
    # 1. Classification stratified quality
    df_cls = pd.DataFrame({"x": list(range(30)), "y": ["no"] * 20 + ["yes"] * 10})
    view_cls = prepare_eligible_dataset(
        df_cls, target_column="y", problem_type="binary_classification", selected_features=["x"]
    )
    sp_cls = generate_dataset_split(
        view_cls,
        SplitConfig(mode="train_test", strategy="stratified", train_size=0.8, test_size=0.2),
        problem_type="binary_classification",
    )
    q_cls = analyze_split_quality(
        df_cls,
        sp_cls,
        target_column="y",
        problem_type="binary_classification",
        selected_features=["x"],
    )
    assert q_cls["partitions"]["train"]["row_count"] == 24
    assert q_cls["partitions"]["test"]["row_count"] == 6
    assert q_cls["partitions"]["test"]["target_summary"]["missing_classes"] == []

    # 2. Group quality verifies zero overlap
    df_grp = pd.DataFrame(
        {
            "x": list(range(20)),
            "grp": [f"G{i // 2}" for i in range(20)],
            "y": [float(i) for i in range(20)],
        }
    )
    view_grp = prepare_eligible_dataset(
        df_grp,
        target_column="y",
        problem_type="regression",
        selected_features=["x"],
        group_column="grp",
    )
    sp_grp = generate_dataset_split(
        view_grp,
        SplitConfig(
            mode="train_test", strategy="group", group_column="grp", train_size=0.8, test_size=0.2
        ),
        problem_type="regression",
    )
    q_grp = analyze_split_quality(
        df_grp,
        sp_grp,
        target_column="y",
        problem_type="regression",
        selected_features=["x"],
        group_column="grp",
    )
    assert q_grp["group_diagnostics"]["zero_group_overlap_verified"] is True

    # 3. Chronological quality verifies ordering and date ranges
    df_time = pd.DataFrame(
        {
            "x": list(range(15)),
            "dt": pd.date_range("2025-01-01", periods=15, freq="D").strftime("%Y-%m-%d"),
            "y": [float(i) for i in range(15)],
        }
    )
    view_time = prepare_eligible_dataset(
        df_time,
        target_column="y",
        problem_type="regression",
        selected_features=["x"],
        time_column="dt",
    )
    sp_time = generate_dataset_split(
        view_time,
        SplitConfig(
            mode="train_test",
            strategy="chronological",
            shuffle=False,
            time_column="dt",
            temporal_gap=1,
            train_size=0.8,
            test_size=0.2,
        ),
        problem_type="regression",
    )
    q_time = analyze_split_quality(
        df_time,
        sp_time,
        target_column="y",
        problem_type="regression",
        selected_features=["x"],
        time_column="dt",
    )
    assert q_time["chronological_diagnostics"]["chronological_order_verified"] is True
    assert q_time["chronological_diagnostics"]["temporal_gap_rows_excluded"] == 1
