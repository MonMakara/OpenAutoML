"""Tests for compatible cross-experiment & historical run comparison (Step 17 / AML-120)."""

from pathlib import Path

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.lifecycle.historical_comparison import HistoricalComparisonService
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.models.training import TrainingCandidate, TrainingRun


def test_historical_comparison_ranks_compatible_and_blocks_incompatible_ranking(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'hist_cmp.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)

    with db.session_scope() as session:
        session.add(
            Dataset(
                id="ds-h1",
                display_name="H1",
                original_filename="h1.csv",
                storage_key="h1.csv",
                file_format="csv",
                file_size_bytes=50,
                sha256_checksum="a" * 64,
                status="ready",
            )
        )
        session.flush()
        session.add(
            Experiment(
                id="exp-h1",
                dataset_id="ds-h1",
                dataset_checksum="a" * 64,
                name="Hist Exp",
                target_column="y",
                problem_type="binary_classification",
                status="ready_for_training",
                config_json="{}",
            )
        )
        session.flush()
        for rid, ck, split_id, score, cfg in (
            ("tr-a", "a" * 64, "sp-1", 0.81, '{"profile": "fast"}'),
            ("tr-b", "a" * 64, "sp-1", 0.89, '{"profile": "balanced"}'),
            ("tr-v2", "b" * 64, "sp-2", 0.95, '{"profile": "balanced"}'),
        ):
            session.add(
                TrainingRun(
                    id=rid,
                    experiment_id="exp-h1",
                    dataset_id="ds-h1",
                    dataset_checksum=ck,
                    split_id=split_id,
                    name=rid,
                    problem_type="binary_classification",
                    profile="fast",
                    primary_metric="f1",
                    status="completed",
                    current_stage="completed",
                    run_config_json=cfg,
                    snapshot_json="{}",
                )
            )
            session.flush()
            session.add(
                TrainingCandidate(
                    training_run_id=rid,
                    execution_order=0,
                    model_id="logistic_regression",
                    display_name="LR",
                    label="LR",
                    status="completed",
                    primary_metric_name="f1",
                    primary_metric_value=score,
                    rank=1,
                )
            )

    svc = HistoricalComparisonService(db)
    # Compatible pair -> ranked accurately + config diff included
    ok = svc.compare_historical_entries(training_run_ids=["tr-a", "tr-b"])
    assert ok["directly_comparable"] is True
    assert ok["ranking_allowed"] is True
    ranks = {e["id"]: e["rank"] for e in ok["entries"]}
    assert ranks["tr-b"] == 1 and ranks["tr-a"] == 2
    assert len(ok["config_diffs"][0]["changes"]) == 1

    # Incompatible dataset version/split -> displayed descriptively, ranking strictly disabled!
    incomp = svc.compare_historical_entries(training_run_ids=["tr-a", "tr-v2"])
    assert incomp["directly_comparable"] is False
    assert incomp["ranking_allowed"] is False
    assert all(e["rank"] is None for e in incomp["entries"])
    assert any("dataset version" in r for r in incomp["incompatibility_reasons"])
