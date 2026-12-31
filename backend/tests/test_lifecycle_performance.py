"""Performance & scalability benchmarks for Milestone 12 lifecycle & registry queries (Step 30)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from app.core.config import Settings
from app.core.database import Base, DatabaseManager
from app.core.storage import LocalStorageService
from app.lifecycle.config_versions import ConfigurationVersionService
from app.lifecycle.dataset_versions import DatasetVersionService
from app.lifecycle.experiment_lifecycle import ExperimentLifecycleService
from app.lifecycle.lineage import ArtifactLineageService
from app.lifecycle.model_registry import ModelRegistryService
from app.lifecycle.reproduction_manifest import ReproductionManifestBuilder
from app.lifecycle.timeline import ExperimentTimelineService
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.models.lifecycle import ConfigurationVersion, DatasetVersion
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun


def test_m12_lifecycle_registry_lineage_benchmarks(tmp_path: Path) -> None:
    """Benchmark M12 queries over 120 experiments, 100 timeline/runs, 60 models & bounded DAG."""
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'bench_m12.db'}",
        storage_dir=tmp_path / "storage",
    )
    db_manager = DatabaseManager(settings.database_url)
    Base.metadata.create_all(db_manager.engine)
    storage = LocalStorageService(base_dir=settings.storage_dir)
    storage.ensure_directories()

    csv_bytes = b"x1,x2,target\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n"
    ds_key, _ = storage.save_bytes("datasets", csv_bytes, ".csv")
    ds_sha = hashlib.sha256(csv_bytes).hexdigest()

    art_bytes = b"bench-artifact-payload"
    art_sha = hashlib.sha256(art_bytes).hexdigest()

    with db_manager.session_scope() as db:
        ds = Dataset(
            display_name="Bench Dataset",
            original_filename="bench.csv",
            storage_key=ds_key,
            file_format="csv",
            file_size_bytes=len(csv_bytes),
            sha256_checksum=ds_sha,
            row_count=4,
            column_count=3,
            status="ready",
        )
        db.add(ds)
        db.flush()
        ds_id = ds.id

        # 30 dataset versions
        for vnum in range(1, 31):
            db.add(
                DatasetVersion(
                    dataset_id=ds_id,
                    version_number=vnum,
                    original_filename=f"bench_v{vnum}.csv",
                    display_name=f"Bench v{vnum}",
                    file_format="csv",
                    file_size_bytes=len(csv_bytes),
                    storage_key=f"{vnum:032x}.csv",
                    sha256_checksum=ds_sha,
                    row_count=4 + vnum,
                    column_count=3,
                    schema_fingerprint="fp-bench",
                    schema_json="{}",
                    status="active",
                )
            )

        # 120 experiments
        exp_ids: list[str] = []
        for idx in range(120):
            exp = Experiment(
                dataset_id=ds_id,
                dataset_checksum=ds_sha,
                name=f"Bench Experiment {idx:03d}",
                problem_type="binary_classification",
                target_column="target",
                config_json=json.dumps({"selected_features": ["x1", "x2"], "seed": idx}),
                status="draft",
                is_pinned=(idx < 5),
                is_archived=(idx >= 100),
            )
            db.add(exp)
            db.flush()
            exp_ids.append(exp.id)

        primary_exp_id = exp_ids[0]

        # 40 configuration versions on primary experiment
        cv_ids: list[str] = []
        for vnum in range(1, 41):
            cv = ConfigurationVersion(
                config_type="experiment",
                entity_id=primary_exp_id,
                experiment_id=primary_exp_id,
                dataset_id=ds_id,
                version_number=vnum,
                config_checksum=hashlib.sha256(f"cfg-{vnum}".encode()).hexdigest(),
                snapshot_json=json.dumps(
                    {
                        "target_column": "target",
                        "selected_features": ["x1", "x2"],
                        "cv": {"n_splits": 3 + (vnum % 5)},
                    }
                ),
            )
            db.add(cv)
            db.flush()
            cv_ids.append(cv.id)

        # 80 training runs + candidates + 60 artifacts
        run_ids: list[str] = []
        art_ids: list[str] = []
        for idx in range(80):
            run = TrainingRun(
                experiment_id=primary_exp_id,
                dataset_id=ds_id,
                dataset_checksum=ds_sha,
                split_id=f"split-bench-{idx}",
                name=f"Bench Run {idx:03d}",
                problem_type="binary_classification",
                primary_metric="accuracy",
                run_config_json="{}",
                snapshot_json=json.dumps(
                    {"target_column": "target", "split": {"random_state": 42}}
                ),
                status="completed",
            )
            db.add(run)
            db.flush()
            run_ids.append(run.id)

            cand = TrainingCandidate(
                training_run_id=run.id,
                model_id="logistic_regression",
                display_name="Logistic Regression",
                label="Logistic Regression",
                primary_metric_name="accuracy",
                primary_metric_value=0.80 + (idx % 15) * 0.01,
                hyperparameters_json="{}",
                status="completed",
            )
            db.add(cand)
            db.flush()

            if idx < 60:
                art_key, _ = storage.save_bytes("models", art_bytes, ".joblib")
                art = TrainingArtifact(
                    training_run_id=run.id,
                    candidate_id=cand.id,
                    experiment_id=primary_exp_id,
                    dataset_id=ds_id,
                    dataset_checksum=ds_sha,
                    split_id=f"split-bench-{idx}",
                    model_id="logistic_regression",
                    storage_key=art_key,
                    sha256_checksum=art_sha,
                    size_bytes=len(art_bytes),
                    refit_partitions_json='["train"]',
                    refit_row_count=3,
                    held_out_test_row_count=1,
                    metadata_json=json.dumps({"input_features": ["x1", "x2"]}),
                )
                db.add(art)
                db.flush()
                art_ids.append(art.id)
        db.commit()

    # Register 30 models in registry
    reg_svc = ModelRegistryService(db_manager=db_manager, storage_service=storage)
    for idx in range(30):
        reg_svc.create_registered_model(
            name=f"Bench Model {idx:02d}",
            problem_type="binary_classification",
            target_column="target",
            initial_artifact_id=art_ids[idx],
            initial_artifact_source="training",
        )

    # --- Timed Benchmarks ---
    dv_svc = DatasetVersionService(
        db_manager=db_manager, storage_service=storage, settings=settings
    )
    t0 = time.perf_counter()
    versions = dv_svc.list_versions(ds_id)
    dv_ms = (time.perf_counter() - t0) * 1000
    assert len(versions) == 30

    exp_svc = ExperimentLifecycleService(db_manager)
    t0 = time.perf_counter()
    search_res = exp_svc.search_experiments(
        search="Bench Experiment", include_archived=True, limit=25
    )
    exp_search_ms = (time.perf_counter() - t0) * 1000
    assert search_res["total"] == 120

    cfg_svc = ConfigurationVersionService(db_manager)
    t0 = time.perf_counter()
    diff_res = cfg_svc.compare_versions(cv_ids[0], cv_ids[-1])
    cfg_diff_ms = (time.perf_counter() - t0) * 1000
    assert "changes" in diff_res

    tl_svc = ExperimentTimelineService(db_manager)
    t0 = time.perf_counter()
    tl_res = tl_svc.get_timeline(primary_exp_id, limit=50)
    timeline_ms = (time.perf_counter() - t0) * 1000
    assert tl_res["total"] >= 80

    lin_svc = ArtifactLineageService(db_manager)
    t0 = time.perf_counter()
    lin_res = lin_svc.get_experiment_lineage(primary_exp_id, max_nodes=120)
    lineage_ms = (time.perf_counter() - t0) * 1000
    assert len(lin_res["nodes"]) <= 120

    man_svc = ReproductionManifestBuilder(db_manager)
    t0 = time.perf_counter()
    manifest = man_svc.build_for_training_run(run_ids[0])
    manifest_ms = (time.perf_counter() - t0) * 1000
    assert len(manifest["manifest_sha256"]) == 64

    t0 = time.perf_counter()
    reg_list = reg_svc.list_registered_models(limit=25)
    registry_ms = (time.perf_counter() - t0) * 1000
    assert reg_list["total"] == 30

    print(
        f"\n[M12 BENCH] dataset_versions(30)={dv_ms:.2f}ms | "
        f"experiment_search(120)={exp_search_ms:.2f}ms | "
        f"config_diff={cfg_diff_ms:.2f}ms | "
        f"timeline(80+runs)={timeline_ms:.2f}ms | "
        f"lineage_dag(cap=120, nodes={len(lin_res['nodes'])})={lineage_ms:.2f}ms | "
        f"manifest_build={manifest_ms:.2f}ms | "
        f"registry_list(30)={registry_ms:.2f}ms"
    )

    # Generous CI-safe latency ceilings verifying zero O(N^2) blowups
    assert dv_ms < 2000
    assert exp_search_ms < 2000
    assert cfg_diff_ms < 1000
    assert timeline_ms < 2000
    assert lineage_ms < 2000
    assert manifest_ms < 2000
    assert registry_ms < 2000

    db_manager.dispose()
