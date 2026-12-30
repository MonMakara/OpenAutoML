"""Tests for all 7 cross-validation strategies, fold membership, and validation guards."""

import numpy as np
import pandas as pd

from app.ml_engine.experiments.config import CrossValidationConfig
from app.ml_engine.experiments.cross_validation import build_cv_splitter, validate_cv_config


def test_all_seven_cv_splitters_produce_valid_disjoint_folds() -> None:
    n = 30
    X = np.arange(n).reshape(-1, 1)
    y_cls = pd.Series(["A"] * 15 + ["B"] * 15)
    groups = pd.Series([f"G{i // 3}" for i in range(n)])  # 10 groups

    for cfg, expected_folds in [
        (CrossValidationConfig(strategy="kfold", n_splits=5), 5),
        (CrossValidationConfig(strategy="stratified_kfold", n_splits=5), 5),
        (CrossValidationConfig(strategy="repeated_kfold", n_splits=3, n_repeats=2), 6),
        (CrossValidationConfig(strategy="repeated_stratified_kfold", n_splits=3, n_repeats=2), 6),
        (CrossValidationConfig(strategy="group_kfold", n_splits=5, shuffle=False), 5),
        (CrossValidationConfig(strategy="stratified_group_kfold", n_splits=5, shuffle=False), 5),
        (CrossValidationConfig(strategy="time_series_split", n_splits=4, shuffle=False, gap=1), 4),
    ]:
        val = validate_cv_config(
            cfg,
            problem_type="binary_classification",
            train_row_count=n,
            y_train=y_cls,
            groups_train=groups,
        )
        assert val["valid"] is True, f"Failed for {cfg.strategy}: {val}"
        splitter = build_cv_splitter(cfg)
        needs_groups = cfg.strategy in ("group_kfold", "stratified_group_kfold")
        folds = list(splitter.split(X, y_cls, groups) if needs_groups else splitter.split(X, y_cls))
        assert len(folds) == expected_folds
        for tr, va in folds:
            assert set(tr).isdisjoint(set(va))
            if cfg.strategy in ("group_kfold", "stratified_group_kfold"):
                assert set(groups.iloc[tr]).isdisjoint(set(groups.iloc[va]))
            if cfg.strategy == "time_series_split":
                assert int(tr.max()) + 1 < int(va.min())


def test_cv_validation_rejects_infeasible_class_and_group_counts() -> None:
    y_rare = pd.Series(["A"] * 18 + ["B"] * 2)
    res = validate_cv_config(
        CrossValidationConfig(strategy="stratified_kfold", n_splits=5),
        problem_type="binary_classification",
        train_row_count=20,
        y_train=y_rare,
    )
    assert res["valid"] is False
    assert any(e["code"] == "INSUFFICIENT_CLASS_COUNT_FOR_CV" for e in res["errors"])

    res_reg = validate_cv_config(
        CrossValidationConfig(strategy="stratified_kfold", n_splits=5),
        problem_type="regression",
        train_row_count=20,
    )
    assert res_reg["valid"] is False
