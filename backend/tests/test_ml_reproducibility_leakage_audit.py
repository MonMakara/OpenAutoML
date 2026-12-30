"""Step 24: Comprehensive reproducibility and data-leakage audit suite (AML-050)."""

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.experiments.common import ExperimentCompatibilityError
from app.ml_engine.experiments.config import (
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
    SplitConfig,
)
from app.ml_engine.experiments.cross_validation import build_cv_splitter
from app.ml_engine.experiments.data_splitter import generate_dataset_split
from app.ml_engine.experiments.experiment_validation import validate_experiment_readiness
from app.ml_engine.experiments.preparation_boundaries import (
    fit_preprocessing_on_training_partition,
    prepare_eligible_dataset,
)
from app.ml_engine.experiments.split_quality import analyze_split_quality
from app.ml_engine.preprocessing.config import PreprocessingConfig, PreprocessingStepConfig


def _build_audit_dataframe(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(77)
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "event_time": dates.astype(str),
            "patient_id": [f"P{i // 4:03d}" for i in range(n)],
            "x_num": rng.normal(50.0, 10.0, size=n),
            "x_miss": [np.nan if i % 10 == 0 else float(i % 25) for i in range(n)],
            "x_cat": [f"cat_{i % 3}" for i in range(n)],
            "target_cls": [int(i % 2) for i in range(n)],
            "target_reg": rng.normal(100.0, 15.0, size=n),
        }
    )


def test_audit_target_exclusion_and_original_df_immutability() -> None:
    df = _build_audit_dataframe(80)
    snapshot_before = df.copy(deep=True)

    with pytest.raises(ExperimentCompatibilityError, match="must not appear"):
        prepare_eligible_dataset(
            df,
            target_column="target_cls",
            problem_type="binary_classification",
            selected_features=["x_num", "target_cls"],
        )

    # Confirm original DataFrame was never mutated.
    pd.testing.assert_frame_equal(df, snapshot_before)


def test_audit_zero_overlap_and_deterministic_reproducibility_across_strategies() -> None:
    df = _build_audit_dataframe(120)

    configs = [
        SplitConfig(
            mode="train_test", strategy="random", train_size=0.8, test_size=0.2, random_state=42
        ),
        SplitConfig(
            mode="train_validation_test",
            strategy="stratified",
            train_size=0.6,
            validation_size=0.2,
            test_size=0.2,
            random_state=42,
        ),
        SplitConfig(
            mode="train_validation_test",
            strategy="group",
            train_size=0.6,
            validation_size=0.2,
            test_size=0.2,
            random_state=42,
            group_column="patient_id",
        ),
        SplitConfig(
            mode="train_validation_test",
            strategy="chronological",
            train_size=0.6,
            validation_size=0.2,
            test_size=0.2,
            shuffle=False,
            random_state=42,
            time_column="event_time",
            temporal_gap=2,
        ),
    ]

    for split_cfg in configs:
        view = prepare_eligible_dataset(
            df,
            target_column="target_cls",
            problem_type="binary_classification",
            selected_features=["x_num", "x_miss", "x_cat"],
            group_column=split_cfg.group_column,
            time_column=split_cfg.time_column,
        )
        res1 = generate_dataset_split(view, split_cfg, problem_type="binary_classification")
        res2 = generate_dataset_split(view, split_cfg, problem_type="binary_classification")

        # Determinism check.
        assert res1.train_indices == res2.train_indices
        assert res1.validation_indices == res2.validation_indices
        assert res1.test_indices == res2.test_indices

        # Strict partition disjointness.
        s_tr = set(res1.train_indices)
        s_va = set(res1.validation_indices)
        s_te = set(res1.test_indices)
        assert not (s_tr & s_va)
        assert not (s_tr & s_te)
        assert not (s_va & s_te)

        # Changing seed on stochastic strategies changes partition membership.
        if split_cfg.strategy in ("random", "stratified", "group"):
            alt_cfg = split_cfg.model_copy(update={"random_state": 999})
            res_alt = generate_dataset_split(view, alt_cfg, problem_type="binary_classification")
            assert res_alt.test_indices != res1.test_indices

        # Group isolation check.
        if split_cfg.strategy == "group":
            quality = analyze_split_quality(
                df,
                res1,
                target_column="target_cls",
                problem_type="binary_classification",
                selected_features=["x_num"],
                group_column="patient_id",
            )
            assert quality["group_diagnostics"]["zero_group_overlap_verified"] is True

        # Strict chronological ordering & gap check.
        if split_cfg.strategy == "chronological":
            quality = analyze_split_quality(
                df,
                res1,
                target_column="target_cls",
                problem_type="binary_classification",
                selected_features=["x_num"],
                time_column="event_time",
            )
            assert quality["chronological_diagnostics"]["chronological_order_verified"] is True
            assert quality["chronological_diagnostics"]["temporal_gap_rows_excluded"] == 4


def test_audit_post_split_preprocessing_zero_test_leakage_and_eval_row_preservation() -> None:
    """Extreme values or duplicates in test set must NEVER influence fitted training statistics
    and must NEVER cause rows to be dropped from evaluation partitions."""
    train_df = pd.DataFrame(
        {
            "x_num": [10.0, 20.0, 30.0, 40.0, 50.0, 10.0, np.nan],
            "x_cat": ["a", "b", "a", "b", "a", "a", "b"],
            "target": [0, 1, 0, 1, 0, 0, 1],
        }
    )
    eval_clean = pd.DataFrame(
        {
            "x_num": [25.0, np.nan, 25.0],
            "x_cat": ["a", "unseen_category", "a"],
            "target": [1, 0, 1],
        }
    )
    eval_extreme = pd.DataFrame(
        {
            "x_num": [1e9, np.nan, 1e9],
            "x_cat": ["a", "unseen_category", "a"],
            "target": [1, 0, 1],
        }
    )

    prep_cfg = PreprocessingConfig(
        name="Leakage Audit Prep",
        target_column="target",
        steps=[
            PreprocessingStepConfig(
                id="s1",
                category="duplicates",
                operation="drop_duplicates",
                columns=[],
                params={"keep": "first"},
            ),
            PreprocessingStepConfig(
                id="s2",
                category="missing_values",
                operation="impute_median",
                columns=["x_num"],
                params={},
            ),
            PreprocessingStepConfig(
                id="s3",
                category="encoding",
                operation="one_hot_encode",
                columns=["x_cat"],
                params={"handle_unknown": "ignore"},
            ),
            PreprocessingStepConfig(
                id="s4",
                category="scaling",
                operation="standard_scale",
                columns=["x_num"],
                params={},
            ),
        ],
    )

    X_tr1, y_tr1, X_ev1, y_ev1, _ = fit_preprocessing_on_training_partition(
        train_df, eval_clean, prep_cfg, target_column="target"
    )
    X_tr2, y_tr2, X_ev2, y_ev2, _ = fit_preprocessing_on_training_partition(
        train_df, eval_extreme, prep_cfg, target_column="target"
    )

    # Training output must be bit-for-bit identical regardless of extreme values in eval_df.
    pd.testing.assert_frame_equal(X_tr1, X_tr2)
    pd.testing.assert_series_equal(y_tr1, y_tr2)
    assert len(X_tr1) == len(y_tr1) == 6  # 1 duplicate row dropped in train only.

    # Eval rows must NEVER be dropped (even duplicated rows in eval stay intact).
    assert len(X_ev1) == len(y_ev1) == 3
    assert len(X_ev2) == len(y_ev2) == 3
    # Imputed & scaled value for row 1 (NaN in both eval sets) must be identical.
    assert np.isclose(X_ev1["x_num"].iloc[1], X_ev2["x_num"].iloc[1])


def test_audit_cv_strictly_inside_training_partition_and_group_isolated() -> None:
    df = _build_audit_dataframe(120)
    split_cfg = SplitConfig(
        mode="train_test",
        strategy="group",
        train_size=0.8,
        test_size=0.2,
        random_state=42,
        group_column="patient_id",
    )
    view = prepare_eligible_dataset(
        df,
        target_column="target_cls",
        problem_type="binary_classification",
        selected_features=["x_num"],
        group_column="patient_id",
    )
    split_res = generate_dataset_split(view, split_cfg, problem_type="binary_classification")
    test_id_set = set(split_res.test_indices)

    cv_cfg = CrossValidationConfig(
        enabled=True, strategy="stratified_group_kfold", n_splits=4, random_state=42
    )
    splitter = build_cv_splitter(cv_cfg)

    train_positions = np.array(split_res.train_indices)
    X_tr = df.iloc[train_positions][["x_num"]]
    y_tr = df.iloc[train_positions]["target_cls"]
    g_tr = df.iloc[train_positions]["patient_id"]

    fold_count = 0
    for fold_tr_idx, fold_va_idx in splitter.split(X_tr, y_tr, groups=g_tr):
        fold_count += 1
        orig_tr = set(train_positions[fold_tr_idx].tolist())
        orig_va = set(train_positions[fold_va_idx].tolist())
        # Held-out test rows NEVER appear in any CV fold.
        assert not (orig_tr & test_id_set)
        assert not (orig_va & test_id_set)
        # Groups NEVER overlap between CV train and CV val folds.
        g_fold_tr = set(g_tr.iloc[fold_tr_idx].tolist())
        g_fold_va = set(g_tr.iloc[fold_va_idx].tolist())
        assert not (g_fold_tr & g_fold_va)
    assert fold_count == 4


def test_audit_missing_targets_never_imputed_and_metric_task_mismatch_blocked() -> None:
    df = _build_audit_dataframe(40)
    df.loc[0, "target_reg"] = np.nan

    cfg = ExperimentConfig(
        name="Audit Regression",
        target_column="target_reg",
        problem_type="regression",
        missing_target_policy="error",
        selected_features=["x_num"],
        split=SplitConfig(mode="train_test", strategy="random", train_size=0.8, test_size=0.2),
        cross_validation=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=3),
        metrics=MetricsConfig(primary_metric="f1", additional_metrics=[]),
    )
    res = validate_experiment_readiness(df, cfg)
    assert res["ready_for_training"] is False
    codes = {e["code"] for e in res["errors"]}
    assert "MISSING_TARGET_VALUES" in codes
    assert "METRIC_INCOMPATIBLE_WITH_TASK" in codes


def test_audit_checksum_mismatch_warning_detected() -> None:
    df = _build_audit_dataframe(40)
    cfg = ExperimentConfig(
        name="Checksum Audit",
        dataset_checksum="0" * 64,
        target_column="target_cls",
        problem_type="binary_classification",
        selected_features=["x_num"],
    )
    res = validate_experiment_readiness(df, cfg, dataset_checksum="f" * 64)
    warn_codes = {w["code"] for w in res["warnings"]}
    assert "DATASET_CHECKSUM_CHANGED" in warn_codes


def test_audit_snapshot_immutability_and_original_file_checksum_invariance(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'audit.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(
        storage_dir=tmp_path / "storage",
        database_url=db_url,
    )
    app = create_app(settings)

    csv_bytes = (
        "x1,x2,label\n" + "\n".join(f"{i},{i * 2},{i % 2}" for i in range(1, 51)) + "\n"
    ).encode("utf-8")
    original_sha = hashlib.sha256(csv_bytes).hexdigest()

    with TestClient(app) as client:
        ds = client.post(
            "/api/datasets/upload",
            files={"file": ("audit.csv", csv_bytes, "text/csv")},
        ).json()
        assert ds["sha256_checksum"] == original_sha

        prep_res = client.post(
            f"/api/datasets/{ds['id']}/preprocessing/configurations",
            json={
                "config": {
                    "name": "Prep v1",
                    "target_column": "label",
                    "steps": [
                        {
                            "id": "s1",
                            "category": "scaling",
                            "operation": "standard_scale",
                            "columns": ["x1"],
                            "params": {},
                        }
                    ],
                }
            },
        )
        assert prep_res.status_code == 201
        prep = prep_res.json()

        exp = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds["id"],
                "config": {
                    "name": "Snapshot Audit",
                    "target_column": "label",
                    "problem_type": "binary_classification",
                    "selected_features": ["x1", "x2"],
                    "preprocessing_config_id": prep["id"],
                },
            },
        ).json()

        client.post(f"/api/experiments/{exp['id']}/split")
        snap = client.post(f"/api/experiments/{exp['id']}/snapshot").json()
        snap_sha_before = snap["snapshot_sha256"]
        assert (
            snap["snapshot"]["preprocessing_config_snapshot"]["steps"][0]["operation"]
            == "standard_scale"
        )

        # Mutate both the preprocessing config AND the draft experiment after snapshotting.
        patch_prep_res = client.patch(
            f"/api/preprocessing/configurations/{prep['id']}",
            json={
                "name": "Prep v2 Mutated",
                "config": {
                    "name": "Prep v2 Mutated",
                    "target_column": "label",
                    "steps": [
                        {
                            "id": "s1",
                            "category": "scaling",
                            "operation": "minmax_scale",
                            "columns": ["x1"],
                            "params": {},
                        }
                    ],
                },
            },
        )
        assert patch_prep_res.status_code == 200
        client.patch(
            f"/api/experiments/{exp['id']}",
            json={"name": "Snapshot Audit Renamed"},
        )

        # Verify saved snapshot is completely immutable.
        snaps_after = client.get(f"/api/experiments/{exp['id']}/snapshots").json()
        assert len(snaps_after) == 1
        assert snaps_after[0]["snapshot_sha256"] == snap_sha_before
        assert (
            snaps_after[0]["snapshot"]["preprocessing_config_snapshot"]["steps"][0]["operation"]
            == "standard_scale"
        )
        assert snaps_after[0]["snapshot"]["experiment_config"]["name"] == "Snapshot Audit"

        # Verify downloaded original file SHA-256 is completely unchanged.
        dl = client.get(f"/api/datasets/{ds['id']}/download")
        assert dl.status_code == 200
        assert hashlib.sha256(dl.content).hexdigest() == original_sha
