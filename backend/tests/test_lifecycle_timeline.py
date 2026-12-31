"""Tests for unified experiment activity timeline (Step 7 / AML-120)."""

from pathlib import Path

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.lifecycle.experiment_lifecycle import ExperimentLifecycleService
from app.lifecycle.timeline import ExperimentTimelineService
from app.models.dataset import Dataset, utc_now
from app.models.experiment import DatasetSplit, Experiment
from app.models.training import TrainingRun


def test_unified_experiment_timeline_aggregates_user_and_system_events(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'timeline.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)

    with db.session_scope() as session:
        session.add(
            Dataset(
                id="ds-tl",
                display_name="TL DS",
                original_filename="tl.csv",
                storage_key="tl1.csv",
                file_format="csv",
                file_size_bytes=42,
                sha256_checksum="a" * 64,
                status="ready",
            )
        )
        session.flush()
        session.add(
            Experiment(
                id="exp-tl",
                dataset_id="ds-tl",
                dataset_checksum="a" * 64,
                name="Timeline Exp",
                target_column="y",
                problem_type="binary_classification",
                status="ready_for_training",
                config_json="{}",
            )
        )
        session.flush()
        session.add(
            DatasetSplit(
                id="sp-tl",
                experiment_id="exp-tl",
                dataset_id="ds-tl",
                dataset_checksum="a" * 64,
                experiment_version=1,
                mode="train_test",
                strategy="stratified",
                random_state=42,
                manifest_storage_key="sp-tl.json",
                manifest_sha256="b" * 64,
                train_count=80,
                validation_count=0,
                test_count=20,
                excluded_count=0,
                quality_summary_json="{}",
            )
        )
        session.add(
            TrainingRun(
                id="tr-tl",
                experiment_id="exp-tl",
                dataset_id="ds-tl",
                dataset_checksum="a" * 64,
                split_id="sp-tl",
                name="Baseline Train",
                problem_type="binary_classification",
                profile="fast",
                primary_metric="f1",
                status="completed",
                current_stage="completed",
                total_candidates=2,
                completed_candidates=2,
                run_config_json="{}",
                snapshot_json="{}",
                completed_at=utc_now(),
            )
        )

    ExperimentLifecycleService(db).archive_experiment("exp-tl", reason="Completed review")
    tl = ExperimentTimelineService(db).get_timeline("exp-tl")
    types = {e["event_type"] for e in tl["items"]}
    assert "experiment_created" in types
    assert "split_manifest_created" in types
    assert "training_submitted" in types
    assert "training_completed" in types
    assert "experiment_archived" in types

    sys_only = ExperimentTimelineService(db).get_timeline("exp-tl", actor_type="system")
    assert all(e["actor_type"] == "system" for e in sys_only["items"])
    assert any(e["event_type"] == "training_completed" for e in sys_only["items"])
