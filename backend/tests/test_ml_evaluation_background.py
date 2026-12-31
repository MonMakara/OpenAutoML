"""Step 21 tests: Isolated background evaluation worker execution & startup recovery."""

import io
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import ExperimentConfig, MetricsConfig, SplitConfig
from app.ml_engine.training.comparison import refit_selected_candidate
from app.ml_engine.training.configuration import CandidateModelConfig, validate_candidate_config
from app.models.dataset import Dataset
from app.models.experiment import DatasetSplit, Experiment
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun
from app.repositories.evaluation_repository import (
    ModelEvaluationCreateParams,
    SQLAlchemyEvaluationRepository,
)
from app.services.evaluation_executor import EvaluationJobManager
from app.services.training_artifact_store import TrainingArtifactStore


def test_background_evaluation_worker_completes_and_recovers_interrupted(tmp_path: Path) -> None:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'eval_bg.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=storage_dir, database_url=db_url)
    db = DatabaseManager(db_url)
    storage = LocalStorageService(storage_dir)

    try:
        # Save CSV dataset
        rng = np.random.default_rng(13)
        df = pd.DataFrame(
            {
                "x1": rng.normal(0, 1, 60),
                "x2": rng.normal(0, 1, 60),
                "target": (rng.normal(0, 1, 60) > 0).astype(int),
            }
        )
        csv_buf = io.BytesIO()
        df.to_csv(csv_buf, index=False)
        csv_buf.seek(0)
        stored_ds = storage.save_stream("datasets", csv_buf, extension=".csv")

        manifest = {
            "dataset_checksum": stored_ds.sha256_checksum,
            "train_indices": list(range(45)),
            "validation_indices": [],
            "test_indices": list(range(45, 60)),
        }
        stored_split = storage.save_stream(
            "reports",
            io.BytesIO(json.dumps(manifest).encode("utf-8")),
            extension=".json",
        )

        exp_cfg = ExperimentConfig(
            name="BG Eval Cls",
            target_column="target",
            problem_type=ProblemType.BINARY_CLASSIFICATION,
            selected_features=["x1", "x2"],
            split=SplitConfig(
                strategy="stratified", train_size=0.75, test_size=0.25, random_state=42
            ),
            metrics=MetricsConfig(primary_metric="f1"),
        )
        cand = validate_candidate_config(
            CandidateModelConfig(model_id="logistic_regression", hyperparameters={}),
            problem_type="binary_classification",
        )
        refit = refit_selected_candidate(
            df, experiment_config=exp_cfg, split_manifest=manifest, candidate=cand
        )
        art_store = TrainingArtifactStore(storage)
        stored_art = art_store.save_refit_artifact(
            refit,
            training_run_id="tr-1",
            candidate_id="tc-1",
            experiment_id="exp-1",
            dataset_id="ds-1",
            dataset_checksum=stored_ds.sha256_checksum,
            split_id="sp-1",
        )

        with db.session_scope() as session:
            ds = Dataset(
                display_name="BG Eval DS",
                original_filename="bg.csv",
                storage_key=stored_ds.storage_key,
                file_format="csv",
                file_size_bytes=stored_ds.size_bytes,
                sha256_checksum=stored_ds.sha256_checksum,
                row_count=60,
                column_count=3,
                status="ready",
            )
            session.add(ds)
            session.flush()
            exp = Experiment(
                dataset_id=ds.id,
                dataset_checksum=ds.sha256_checksum,
                name="BG Eval Cls",
                target_column="target",
                problem_type="binary_classification",
                status="ready_for_training",
                config_json=exp_cfg.model_dump_json(),
            )
            session.add(exp)
            session.flush()
            sp = DatasetSplit(
                experiment_id=exp.id,
                dataset_id=ds.id,
                dataset_checksum=ds.sha256_checksum,
                experiment_version=1,
                mode="train_test",
                strategy="stratified",
                random_state=42,
                manifest_storage_key=stored_split.storage_key,
                manifest_sha256=stored_split.sha256_checksum,
                train_count=45,
                validation_count=0,
                test_count=15,
                excluded_count=0,
                quality_summary_json="{}",
            )
            session.add(sp)
            session.flush()
            tr = TrainingRun(
                experiment_id=exp.id,
                dataset_id=ds.id,
                dataset_checksum=ds.sha256_checksum,
                split_id=sp.id,
                name="BG Run",
                problem_type="binary_classification",
                profile="fast",
                primary_metric="f1",
                status="completed",
                current_stage="completed",
                run_config_json="{}",
                snapshot_json="{}",
                warnings_json="[]",
            )
            session.add(tr)
            session.flush()
            tc = TrainingCandidate(
                training_run_id=tr.id,
                execution_order=1,
                model_id="logistic_regression",
                display_name="Logistic Regression",
                label="LR",
                status="completed",
                primary_metric_name="f1",
                primary_metric_value=0.75,
                hyperparameters_json="{}",
                effective_hyperparameters_json="{}",
                metrics_json="{}",
                fold_results_json="[]",
                applied_adjustments_json="[]",
                warnings_json="[]",
            )
            session.add(tc)
            session.flush()
            art = TrainingArtifact(
                training_run_id=tr.id,
                candidate_id=tc.id,
                experiment_id=exp.id,
                dataset_id=ds.id,
                dataset_checksum=ds.sha256_checksum,
                split_id=sp.id,
                model_id="logistic_regression",
                storage_key=stored_art.storage_key,
                sha256_checksum=stored_art.sha256_checksum,
                size_bytes=stored_art.size_bytes,
                refit_partitions_json='["train"]',
                refit_row_count=45,
                held_out_test_row_count=15,
                metadata_json="{}",
            )
            session.add(art)
            session.flush()

            repo = SQLAlchemyEvaluationRepository(session)
            eval_rec = repo.create(
                ModelEvaluationCreateParams(
                    experiment_id=exp.id,
                    snapshot_id=None,
                    dataset_id=ds.id,
                    dataset_checksum=ds.sha256_checksum,
                    split_id=sp.id,
                    training_run_id=tr.id,
                    optimization_run_id=None,
                    candidate_or_trial_id=tc.id,
                    artifact_id=art.id,
                    artifact_source="training",
                    model_id="logistic_regression",
                    display_name="Logistic Regression",
                    name="BG Held-Out Evaluation",
                    problem_type="binary_classification",
                    evaluation_source="held_out_test",
                    primary_metric="f1",
                    idempotency_fingerprint="bg" * 32,
                    evaluation_config_json=json.dumps({"confirmed_final_evaluation": True}),
                )
            )
            eval_id = eval_rec.id

            # Also create a stale "running" record to test startup recovery
            stale = repo.create(
                ModelEvaluationCreateParams(
                    experiment_id=exp.id,
                    snapshot_id=None,
                    dataset_id=ds.id,
                    dataset_checksum=ds.sha256_checksum,
                    split_id=sp.id,
                    training_run_id=tr.id,
                    optimization_run_id=None,
                    candidate_or_trial_id=tc.id,
                    artifact_id=art.id,
                    artifact_source="training",
                    model_id="logistic_regression",
                    display_name="Logistic Regression",
                    name="Stale Evaluation",
                    problem_type="binary_classification",
                    evaluation_source="validation_partition",
                    primary_metric="f1",
                    idempotency_fingerprint="st" * 32,
                    evaluation_config_json="{}",
                    status="running",
                )
            )
            stale_id = stale.id

        mgr = EvaluationJobManager(db_manager=db, settings=settings)
        recovered = mgr.recover_interrupted_evaluations()
        assert recovered == 2  # both pending & stale running (prior to submit)

        # Reset our target eval to pending and submit via subprocess
        with db.session_scope() as session:
            repo = SQLAlchemyEvaluationRepository(session)
            target = repo.get(eval_id)
            assert target is not None
            repo.update_fields(target, status="pending", error_message=None, completed_at=None)

        mgr.submit(eval_id)
        deadline = time.monotonic() + 25.0
        final_status = "pending"
        while time.monotonic() < deadline:
            with db.session_scope() as session:
                rec_now = SQLAlchemyEvaluationRepository(session).get(eval_id)
                assert rec_now is not None
                final_status = rec_now.status
                if final_status in {"completed", "failed", "cancelled"}:
                    assert final_status == "completed", f"Worker failed: {rec_now.error_message}"
                    assert rec_now.is_immutable is True
                    assert rec_now.n_observations == 15
                    assert rec_now.diagnostics_storage_key is not None
                    break
            time.sleep(0.15)
        assert final_status == "completed"

        with db.session_scope() as session:
            stale_now = SQLAlchemyEvaluationRepository(session).get(stale_id)
            assert stale_now is not None and stale_now.status == "interrupted"

        mgr.shutdown()
    finally:
        db.dispose()
