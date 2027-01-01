"""Performance & resource benchmarks for Milestone 13 inference, caching, batch & exports (Step 30)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import statistics
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from app.core.config import Settings
from app.core.database import Base, DatabaseManager
from app.core.storage import LocalStorageService
from app.inference.batch_prediction import BatchPredictionService
from app.inference.exporter import ModelExportService
from app.inference.input_schema import derive_prediction_input_schema
from app.inference.model_resolver import BoundedArtifactModelCache, RegisteredModelResolver
from app.inference.predictor import predict_single_record
from app.lifecycle.model_registry import ModelRegistryService
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun
from app.services.training_artifact_store import ClassificationArtifactStore


def _seed_registered_classifier(tmp_path: Path, *, estimator_name: str = "logistic_regression"):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'perf.db'}",
        storage_dir=tmp_path / "storage",
    )
    db = DatabaseManager(settings.database_url)
    Base.metadata.create_all(db.engine)
    storage = LocalStorageService(base_dir=settings.storage_dir)
    storage.ensure_directories()
    store = ClassificationArtifactStore(storage)

    rng = np.random.default_rng(42)
    n = 120
    df = pd.DataFrame(
        {
            "f1": rng.normal(10.0, 2.5, size=n),
            "f2": rng.uniform(0.0, 100.0, size=n),
            "cat": rng.choice(["alpha", "beta", "gamma"], size=n),
        }
    )
    df["target"] = np.where(df["f1"] + 0.05 * df["f2"] > 12.5, "Yes", "No")
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    ds_key, _ = storage.save_bytes("datasets", csv_bytes, ".csv")
    ds_sha = hashlib.sha256(csv_bytes).hexdigest()

    lm = TargetLabelManager(problem_type="binary_classification").fit(df["target"])
    est = (
        RandomForestClassifier(n_estimators=25, random_state=42)
        if estimator_name == "random_forest_classifier"
        else LogisticRegression(max_iter=300)
    )
    pipe = ClassificationTrainingPipeline(
        estimator=est,
        model_spec=DEFAULT_MODEL_REGISTRY.get(estimator_name),
        selected_features=["f1", "f2", "cat"],
        target_column="target",
    )
    pipe.fit(df[["f1", "f2", "cat"]], lm.transform(df["target"]))

    refit = RefitResult(
        model_id=estimator_name,
        display_name=estimator_name,
        label=estimator_name,
        fitted_pipeline=pipe,
        label_manager=lm,
        label_mapping={"classes": [str(c) for c in lm.classes_]},
        input_features=["f1", "f2", "cat"],
        output_features=list(pipe.output_features_),
        effective_hyperparameters={},
        applied_adjustments=[],
        refit_partitions_used=["train"],
        refit_row_count=len(df),
        held_out_test_row_count=0,
        fit_duration_seconds=0.05,
        resampling_summary=None,
        warnings=[],
    )

    with db.session_scope() as session:
        ds = Dataset(
            display_name="perf_ds",
            original_filename="perf.csv",
            storage_key=ds_key,
            file_format="csv",
            file_size_bytes=len(csv_bytes),
            sha256_checksum=ds_sha,
            row_count=len(df),
            column_count=len(df.columns),
            status="ready",
        )
        session.add(ds)
        session.flush()
        exp = Experiment(
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            name="Perf Exp",
            target_column="target",
            problem_type="binary_classification",
            status="draft",
            config_json="{}",
        )
        session.add(exp)
        session.flush()
        run = TrainingRun(
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id="s-perf",
            name="Perf Run",
            problem_type="binary_classification",
            status="completed",
            primary_metric="f1",
            run_config_json="{}",
            snapshot_json="{}",
        )
        session.add(run)
        session.flush()
        cand = TrainingCandidate(
            training_run_id=run.id,
            model_id=estimator_name,
            display_name=estimator_name,
            label=estimator_name,
            status="completed",
            primary_metric_name="f1",
            hyperparameters_json="{}",
        )
        session.add(cand)
        session.flush()
        stored = store.save_refit_artifact(
            refit,
            training_run_id=run.id,
            candidate_id=cand.id,
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id="s-perf",
        )
        art = TrainingArtifact(
            training_run_id=run.id,
            candidate_id=cand.id,
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id="s-perf",
            model_id=estimator_name,
            storage_key=stored.storage_key,
            sha256_checksum=stored.sha256_checksum,
            size_bytes=stored.size_bytes,
            refit_partitions_json='["train"]',
            refit_row_count=len(df),
            held_out_test_row_count=0,
            metadata_json=json.dumps(stored.metadata),
        )
        session.add(art)
        session.flush()
        art_id = art.id

    reg = ModelRegistryService(db_manager=db, storage_service=storage)
    model = reg.create_registered_model(
        name=f"PerfModel-{estimator_name}",
        problem_type="binary_classification",
        target_column="target",
        initial_artifact_id=art_id,
        initial_artifact_source="training",
    )
    version_id = model["versions"][0]["id"]
    return settings, db, storage, version_id


def test_inference_performance_benchmarks(tmp_path: Path):
    settings, db, storage, version_id = _seed_registered_classifier(
        tmp_path, estimator_name="random_forest_classifier"
    )
    cache = BoundedArtifactModelCache(max_entries=2)
    resolver = RegisteredModelResolver(db_manager=db, storage_service=storage, cache=cache)

    # 1. Cold artifact load vs bounded cache hit
    ctx = resolver.resolve_by_version_id(version_id)
    t0 = time.perf_counter()
    bundle_cold = resolver.load_bundle(ctx)
    cold_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    bundle_warm = resolver.load_bundle(ctx)
    warm_ms = (time.perf_counter() - t1) * 1000.0
    assert bundle_cold is bundle_warm
    assert cache.stats()["size"] == 1
    assert cache.stats()["hits"] >= 1

    # 2. Warm single-record prediction latency (50 iterations)
    schema = derive_prediction_input_schema(ctx, bundle_warm)
    latencies_ms: list[float] = []
    for i in range(50):
        t_s = time.perf_counter()
        res = predict_single_record(
            {"f1": 11.0 + (i % 5) * 0.2, "f2": 45.0, "cat": "alpha"},
            ctx=ctx,
            bundle=bundle_warm,
            schema=schema,
        )
        latencies_ms.append((time.perf_counter() - t_s) * 1000.0)
        assert res["prediction"] in {"Yes", "No"}
    mean_single_ms = statistics.mean(latencies_ms)
    p95_single_ms = sorted(latencies_ms)[int(0.95 * len(latencies_ms)) - 1]

    # 3. Thread-safe concurrent single predictions (8 threads x 10 calls = 80 predictions)
    def _worker(idx: int) -> str:
        c = resolver.resolve_by_version_id(version_id)
        b = resolver.load_bundle(c)
        out = predict_single_record(
            {"f1": 9.0 + (idx % 4), "f2": 50.0, "cat": "beta"},
            ctx=c,
            bundle=b,
            schema=schema,
        )
        return str(out["prediction"])

    t_conc = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(80)))
    conc_ms = (time.perf_counter() - t_conc) * 1000.0
    assert len(results) == 80
    assert all(r in {"Yes", "No"} for r in results)

    # 4. Chunked batch prediction throughput on 2,000 rows
    rng = np.random.default_rng(7)
    n_rows = 2000
    batch_df = pd.DataFrame(
        {
            "f1": rng.normal(10.0, 2.0, size=n_rows),
            "f2": rng.uniform(0.0, 100.0, size=n_rows),
            "cat": rng.choice(["alpha", "beta", "gamma"], size=n_rows),
        }
    )
    batch_csv = batch_df.to_csv(index=False).encode("utf-8")
    batch_svc = BatchPredictionService(
        db_manager=db, storage_service=storage, settings=settings, resolver=resolver
    )
    t_b0 = time.perf_counter()
    staged = batch_svc.stage_batch_prediction(
        model_version_id=version_id,
        stream=io.BytesIO(batch_csv),
        original_filename="batch_2000.csv",
        failure_policy="strict",
    )
    completed = batch_svc.execute_staged_batch(staged["id"], chunk_size=250)
    batch_ms = (time.perf_counter() - t_b0) * 1000.0
    rows_per_sec = n_rows / (batch_ms / 1000.0)
    assert completed["status"] == "completed"
    assert completed["successful_row_count"] == n_rows

    # 5. Portable ZIP export + parity verification duration
    exp_svc = ModelExportService(
        db_manager=db, storage_service=storage, settings=settings, resolver=resolver
    )
    t_e0 = time.perf_counter()
    staged_exp = exp_svc.stage_export(version_id, export_format="openautoml_package")
    done_exp = exp_svc.execute_staged_export(staged_exp["id"])
    export_ms = (time.perf_counter() - t_e0) * 1000.0
    assert done_exp["status"] == "completed"
    assert done_exp["parity_verification"]["status"] == "verified"

    print(
        f"\n[M13 BENCH] cold_artifact_load_ms={cold_ms:.2f} "
        f"warm_cache_hit_ms={warm_ms:.4f} "
        f"single_mean_ms={mean_single_ms:.2f} single_p95_ms={p95_single_ms:.2f} "
        f"concurrent_80_preds_ms={conc_ms:.2f} "
        f"batch_2000_rows_ms={batch_ms:.2f} batch_rows_per_sec={rows_per_sec:.1f} "
        f"portable_zip_export_parity_ms={export_ms:.2f}"
    )
    assert warm_ms < max(cold_ms, 5.0)
    assert batch_ms < 30000.0
    assert export_ms < 15000.0
