"""Tests for immutable configuration version tracking & structured diffing (AML-120)."""

from pathlib import Path

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.lifecycle.config_versions import ConfigurationVersionService
from app.models.dataset import Dataset
from app.models.experiment import Experiment


def test_configuration_version_tracking_and_structured_diff(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'cfg_ver.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)

    with db.session_scope() as session:
        session.add(
            Dataset(
                id="ds-c1",
                display_name="D",
                original_filename="d.csv",
                storage_key="c1.csv",
                file_format="csv",
                file_size_bytes=50,
                sha256_checksum="a" * 64,
                status="ready",
            )
        )
        session.flush()
        session.add(
            Experiment(
                id="exp-c1",
                dataset_id="ds-c1",
                dataset_checksum="a" * 64,
                name="Config Exp",
                target_column="y",
                problem_type="binary_classification",
                status="draft",
                config_json="{}",
            )
        )

    svc = ConfigurationVersionService(db)
    v1 = svc.record_version(
        config_type="experiment",
        entity_id="exp-c1",
        experiment_id="exp-c1",
        dataset_id="ds-c1",
        snapshot={
            "target_column": "y",
            "selected_features": ["x1", "x2"],
            "split": {"strategy": "stratified", "random_state": 42},
            "metrics": {"primary_metric": "f1"},
        },
        description="Initial config",
    )
    v2 = svc.record_version(
        config_type="experiment",
        entity_id="exp-c1",
        experiment_id="exp-c1",
        dataset_id="ds-c1",
        parent_version_id=v1["id"],
        snapshot={
            "target_column": "y",
            "selected_features": ["x1", "x2", "x3"],
            "split": {"strategy": "stratified", "random_state": 7},
            "metrics": {"primary_metric": "roc_auc"},
        },
        description="Added x3 and changed seed & metric",
    )

    assert v1["version_number"] == 1
    assert v2["version_number"] == 2
    assert v1["config_checksum"] != v2["config_checksum"]

    diff = svc.compare_versions(v1["id"], v2["id"])
    assert diff["identical"] is False
    assert diff["change_count"] == 3
    assert set(diff["changed_categories"]) == {
        "selected_features",
        "random_state",
        "evaluation_metrics",
    }
    assert len(svc.list_experiment_versions("exp-c1")) == 2
