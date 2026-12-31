"""Tests for tolerance-aware reproducibility verification (Step 16 / AML-120)."""

import json
from pathlib import Path

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.lifecycle.reproduction_verification import ReproductionVerificationService
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.models.lifecycle import ReproductionRun
from app.models.training import TrainingCandidate, TrainingRun


def test_reproduction_verification_checks_metrics_folds_and_tolerances(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'repro_ver.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)

    with db.session_scope() as session:
        session.add(
            Dataset(
                id="ds-rv",
                display_name="D",
                original_filename="d.csv",
                storage_key="rv.csv",
                file_format="csv",
                file_size_bytes=50,
                sha256_checksum="a" * 64,
                status="ready",
            )
        )
        session.flush()
        session.add(
            Experiment(
                id="exp-rv",
                dataset_id="ds-rv",
                dataset_checksum="a" * 64,
                name="RV Exp",
                target_column="y",
                problem_type="binary_classification",
                status="ready_for_training",
                config_json="{}",
            )
        )
        session.flush()
        for rid, score, fold_scores in (
            ("tr-ref", 0.8500, [0.84, 0.86]),
            ("tr-match", 0.85005, [0.8402, 0.8601]),
            ("tr-drift", 0.7200, [0.71, 0.73]),
        ):
            session.add(
                TrainingRun(
                    id=rid,
                    experiment_id="exp-rv",
                    dataset_id="ds-rv",
                    dataset_checksum="a" * 64,
                    split_id="sp-rv",
                    name=rid,
                    problem_type="binary_classification",
                    profile="fast",
                    primary_metric="f1",
                    status="completed",
                    current_stage="completed",
                    run_config_json="{}",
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
                    fold_results_json=json.dumps(
                        [
                            {"fold": idx, "primary_metric_value": fs}
                            for idx, fs in enumerate(fold_scores)
                        ]
                    ),
                )
            )
        session.add(
            ReproductionRun(
                id="rep-ok",
                reference_run_type="training",
                reference_run_id="tr-ref",
                reference_experiment_id="exp-rv",
                mode="reproduce_configuration",
                reproduced_run_id="tr-match",
                status="running",
                verification_status="pending",
                manifest_sha256="c" * 64,
                manifest_json="{}",
            )
        )
        session.add(
            ReproductionRun(
                id="rep-drift",
                reference_run_type="training",
                reference_run_id="tr-ref",
                reference_experiment_id="exp-rv",
                mode="reproduce_configuration",
                reproduced_run_id="tr-drift",
                status="running",
                verification_status="pending",
                manifest_sha256="c" * 64,
                manifest_json="{}",
            )
        )

    svc = ReproductionVerificationService(db)
    res_ok = svc.verify_reproduction("rep-ok", metric_abs_tolerance=1e-3, fold_abs_tolerance=1e-3)
    assert res_ok["verification_status"] == "numerically_consistent"
    assert (
        res_ok["comparison"]["candidate_comparisons"][0]["fold_comparisons"][0]["within_tolerance"]
        is True
    )

    res_drift = svc.verify_reproduction(
        "rep-drift", metric_abs_tolerance=1e-3, fold_abs_tolerance=1e-3
    )
    assert res_drift["verification_status"] == "different_numerical_results"
