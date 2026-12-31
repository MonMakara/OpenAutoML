"""Tests for extended experiment lifecycle management (archive/restore/pin/search) (AML-120)."""

from pathlib import Path

import pytest

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.lifecycle.exceptions import LifecycleError
from app.lifecycle.experiment_lifecycle import ExperimentLifecycleService
from app.models.dataset import Dataset
from app.models.experiment import Experiment, ExperimentSnapshot


def test_experiment_lifecycle_archive_restore_pin_rename_and_snapshot_immutability(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'exp_lc.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)

    with db.session_scope() as session:
        ds = Dataset(
            id="ds-1",
            display_name="DS",
            original_filename="d.csv",
            storage_key="k1.csv",
            file_format="csv",
            file_size_bytes=100,
            sha256_checksum="a" * 64,
            row_count=10,
            column_count=2,
            status="ready",
        )
        session.add(ds)
        session.flush()
        exp1 = Experiment(
            id="exp-1",
            dataset_id="ds-1",
            dataset_checksum="a" * 64,
            name="Churn Baseline",
            description="Initial experiment",
            target_column="churn",
            problem_type="binary_classification",
            status="draft",
            config_json='{"name": "Churn Baseline"}',
        )
        exp2 = Experiment(
            id="exp-2",
            dataset_id="ds-1",
            dataset_checksum="a" * 64,
            name="Price Forecast",
            description="Regression test",
            target_column="price",
            problem_type="regression",
            status="ready_for_training",
            config_json='{"name": "Price Forecast"}',
        )
        session.add_all([exp1, exp2])
        session.flush()
        snap = ExperimentSnapshot(
            id="snap-1",
            experiment_id="exp-1",
            dataset_id="ds-1",
            dataset_checksum="a" * 64,
            experiment_version=1,
            snapshot_sha256="b" * 64,
            snapshot_json='{"name": "Churn Baseline"}',
        )
        session.add(snap)

    svc = ExperimentLifecycleService(db)

    # Pin exp2 -> pinned experiments sort first
    svc.set_pinned("exp-2", pinned=True)
    listed = svc.search_experiments()
    assert listed["total"] == 2
    assert listed["items"][0]["id"] == "exp-2"
    assert listed["items"][0]["is_pinned"] is True

    # Rename & add notes to exp1 -> historical snapshot stays untouched
    updated = svc.update_metadata("exp-1", name="Churn v2", notes="Comparing tree depths")
    assert updated["name"] == "Churn v2"
    assert updated["notes"] == "Comparing tree depths"
    with db.session_scope() as session:
        assert (
            session.get(ExperimentSnapshot, "snap-1").snapshot_json == '{"name": "Churn Baseline"}'
        )

    # Archive hides from default search, unpins, and blocks pinning while archived
    arch = svc.archive_experiment("exp-2", reason="Superseded")
    assert arch["is_archived"] is True
    assert arch["is_pinned"] is False
    assert svc.search_experiments()["total"] == 1
    assert svc.search_experiments(include_archived=True)["total"] == 2
    with pytest.raises(LifecycleError):
        svc.set_pinned("exp-2", pinned=True)

    # Restore brings back into active search
    restored = svc.restore_experiment("exp-2")
    assert restored["is_archived"] is False
    assert svc.search_experiments(search="forecast")["total"] == 1
