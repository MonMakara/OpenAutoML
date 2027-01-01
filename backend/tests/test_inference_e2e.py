"""End-to-end tests for Milestone 13 across binary, multiclass, regression, batch, ZIP script execution & restart (Steps 33-34)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from app.core.config import Settings
from app.core.database import Base, DatabaseManager
from app.core.storage import LocalStorageService
from app.lifecycle.model_registry import ModelRegistryService
from app.main import create_app
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult, RegressionRefitResult
from app.ml_engine.training.configuration import TargetTransformConfig
from app.ml_engine.training.regression import models as _reg_models  # noqa: F401
from app.ml_engine.training.regression.pipeline import RegressionTrainingPipeline
from app.ml_engine.training.regression.target_transforms import (
    wrap_regressor_with_target_transform,
)
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun
from app.services.training_artifact_store import ClassificationArtifactStore


def _seed_registered(
    db: DatabaseManager,
    storage: LocalStorageService,
    *,
    df: pd.DataFrame,
    target_col: str,
    problem_type: str,
    model_id: str,
    refit: RefitResult | RegressionRefitResult,
    name: str,
    existing_rm_id: str | None = None,
) -> tuple[str, str]:
    store = ClassificationArtifactStore(storage)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    ds_key, _ = storage.save_bytes("datasets", csv_bytes, ".csv")
    ds_sha = hashlib.sha256(csv_bytes).hexdigest()

    with db.session_scope() as session:
        ds = Dataset(
            display_name=f"{name}_ds",
            original_filename=f"{name}.csv",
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
            name=f"{name}_exp",
            problem_type=problem_type,
            target_column=target_col,
            config_json="{}",
            status="draft",
        )
        session.add(exp)
        session.flush()
        run = TrainingRun(
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id=f"split-{name}",
            name=f"{name}_run",
            problem_type=problem_type,
            primary_metric="r2" if problem_type == "regression" else "accuracy",
            run_config_json="{}",
            snapshot_json="{}",
            status="completed",
        )
        session.add(run)
        session.flush()
        cand = TrainingCandidate(
            training_run_id=run.id,
            model_id=model_id,
            display_name=model_id,
            label=model_id,
            primary_metric_name="r2" if problem_type == "regression" else "accuracy",
            hyperparameters_json="{}",
            status="completed",
        )
        session.add(cand)
        session.flush()
        saved = store.save_refit_artifact(
            refit,
            training_run_id=run.id,
            candidate_id=cand.id,
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id=f"split-{name}",
        )
        art = TrainingArtifact(
            training_run_id=run.id,
            candidate_id=cand.id,
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id=f"split-{name}",
            model_id=model_id,
            storage_key=saved.storage_key,
            sha256_checksum=saved.sha256_checksum,
            size_bytes=saved.size_bytes,
            refit_partitions_json='["train"]',
            refit_row_count=len(df),
            held_out_test_row_count=0,
            metadata_json=json.dumps(saved.metadata),
        )
        session.add(art)
        session.commit()
        art_id = art.id

    reg = ModelRegistryService(db_manager=db, storage_service=storage)
    if existing_rm_id is None:
        rm = reg.create_registered_model(
            name=name,
            problem_type=problem_type,
            target_column=target_col,
            initial_artifact_id=art_id,
            initial_artifact_source="training",
        )
        return rm["id"], rm["versions"][0]["id"]
    mv = reg.register_version(existing_rm_id, artifact_id=art_id, artifact_source="training")
    return existing_rm_id, mv["id"]


def test_end_to_end_binary_multiclass_regression_batch_export_standalone_script_and_restart(
    tmp_path: Path,
):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'e2e.db'}",
        storage_dir=tmp_path / "storage",
    )
    app1 = create_app(settings=settings)
    db: DatabaseManager = app1.state.db_manager
    Base.metadata.create_all(db.engine)
    storage: LocalStorageService = app1.state.storage_service
    storage.ensure_directories()

    # 1. Seed Binary Classification (v1 + v2 for alias independence)
    bin_df = pd.DataFrame(
        {
            "hours": [1.0, 2.0, 3.0, 7.0, 8.0, 9.0],
            "plan": ["basic", "basic", "pro", "basic", "pro", "pro"],
            "passed": ["No", "No", "No", "Yes", "Yes", "Yes"],
        }
    )
    bin_lm = TargetLabelManager(problem_type="binary_classification").fit(bin_df["passed"])
    bin_pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=DEFAULT_MODEL_REGISTRY.get("logistic_regression"),
        selected_features=["hours", "plan"],
        target_column="passed",
    )
    bin_pipe.fit(bin_df[["hours", "plan"]], bin_lm.transform(bin_df["passed"]))
    bin_refit = RefitResult(
        model_id="logistic_regression",
        display_name="Binary LR",
        label="Binary LR",
        fitted_pipeline=bin_pipe,
        label_manager=bin_lm,
        label_mapping={"classes": [str(c) for c in bin_lm.classes_]},
        input_features=["hours", "plan"],
        output_features=list(bin_pipe.output_features_),
        effective_hyperparameters={},
        applied_adjustments=[],
        refit_partitions_used=["train"],
        refit_row_count=len(bin_df),
        held_out_test_row_count=0,
        fit_duration_seconds=0.01,
        resampling_summary=None,
        warnings=[],
    )
    bin_rm_id, bin_v1_id = _seed_registered(
        db,
        storage,
        df=bin_df,
        target_col="passed",
        problem_type="binary_classification",
        model_id="logistic_regression",
        refit=bin_refit,
        name="E2E Binary",
    )
    _, bin_v2_id = _seed_registered(
        db,
        storage,
        df=bin_df,
        target_col="passed",
        problem_type="binary_classification",
        model_id="logistic_regression",
        refit=bin_refit,
        name="E2E Binary v2",
        existing_rm_id=bin_rm_id,
    )

    # 2. Seed Multiclass Classification
    mc_df = pd.DataFrame(
        {
            "f1": [0.1, 0.2, 0.3, 5.0, 5.1, 5.2, 10.0, 10.1, 10.2],
            "f2": [1.0, 1.1, 0.9, 5.0, 4.9, 5.1, 0.2, 0.1, 0.3],
            "cls": ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
        }
    )
    mc_lm = TargetLabelManager(problem_type="multiclass_classification").fit(mc_df["cls"])
    mc_pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=300),
        model_spec=DEFAULT_MODEL_REGISTRY.get("logistic_regression"),
        selected_features=["f1", "f2"],
        target_column="cls",
    )
    mc_pipe.fit(mc_df[["f1", "f2"]], mc_lm.transform(mc_df["cls"]))
    mc_refit = RefitResult(
        model_id="logistic_regression",
        display_name="MC LR",
        label="MC LR",
        fitted_pipeline=mc_pipe,
        label_manager=mc_lm,
        label_mapping={"classes": [str(c) for c in mc_lm.classes_]},
        input_features=["f1", "f2"],
        output_features=list(mc_pipe.output_features_),
        effective_hyperparameters={},
        applied_adjustments=[],
        refit_partitions_used=["train"],
        refit_row_count=len(mc_df),
        held_out_test_row_count=0,
        fit_duration_seconds=0.01,
        resampling_summary=None,
        warnings=[],
    )
    _, mc_vid = _seed_registered(
        db,
        storage,
        df=mc_df,
        target_col="cls",
        problem_type="multiclass_classification",
        model_id="logistic_regression",
        refit=mc_refit,
        name="E2E Multiclass",
    )

    # 3. Seed Regression with log1p target transform
    reg_df = pd.DataFrame(
        {
            "sqft": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
            "price": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0],
        }
    )
    y_reg = reg_df["price"].to_numpy(dtype=np.float64)
    wrapped_est, _ = wrap_regressor_with_target_transform(
        Ridge(alpha=0.1), TargetTransformConfig(method="log1p"), y_reg
    )
    reg_pipe = RegressionTrainingPipeline(
        estimator=wrapped_est,
        model_spec=DEFAULT_MODEL_REGISTRY.get("linear_regression"),
        selected_features=["sqft"],
        target_column="price",
    )
    reg_pipe.fit(reg_df[["sqft"]], y_reg)
    reg_refit = RegressionRefitResult(
        model_id="linear_regression",
        display_name="E2E Ridge log1p",
        label="E2E Ridge log1p",
        fitted_pipeline=reg_pipe,
        input_features=["sqft"],
        output_features=list(reg_pipe.output_features_),
        effective_hyperparameters={},
        applied_adjustments=[],
        refit_partitions_used=["train"],
        refit_row_count=len(reg_df),
        held_out_test_row_count=0,
        fit_duration_seconds=0.01,
        target_transform_method="log1p",
        target_metadata={"units": "USD"},
        warnings=[],
    )
    _, reg_vid = _seed_registered(
        db,
        storage,
        df=reg_df,
        target_col="price",
        problem_type="regression",
        model_id="linear_regression",
        refit=reg_refit,
        name="E2E Regression",
    )

    with TestClient(app1) as client:
        # Step A: Schemas + Single predictions (normal, missing value, unseen category)
        for vid in (bin_v1_id, mc_vid, reg_vid):
            s_resp = client.get(f"/api/models/versions/{vid}/input-schema")
            assert s_resp.status_code == 200

        bin_pred = client.post(
            f"/api/models/versions/{bin_v1_id}/predict",
            json={"features": {"hours": 8.5, "plan": "enterprise_unseen"}},
        )
        assert bin_pred.status_code == 200
        bin_data = bin_pred.json()
        assert bin_data["prediction"] == "Yes"
        assert any(w["code"] == "UNSEEN_CATEGORY" for w in bin_data["warnings"])
        single_pred_id = bin_data["prediction_id"]

        # Missing numerical value handled by fitted pipeline imputer
        miss_pred = client.post(
            f"/api/models/versions/{bin_v1_id}/predict",
            json={"features": {"hours": None, "plan": "pro"}},
        )
        assert miss_pred.status_code == 200
        assert any(w["code"] == "MISSING_INPUT_VALUE" for w in miss_pred.json()["warnings"])

        # Multiclass & Regression predictions
        mc_pred = client.post(
            f"/api/models/versions/{mc_vid}/predict",
            json={"features": {"f1": 5.1, "f2": 5.0}},
        )
        assert mc_pred.status_code == 200
        assert mc_pred.json()["prediction"] == "B"

        reg_pred = client.post(
            f"/api/models/versions/{reg_vid}/predict",
            json={"features": {"sqft": 300.0}},
        )
        assert reg_pred.status_code == 200
        assert 1500.0 < float(reg_pred.json()["prediction"]) < 4500.0

        # Step B: Local explanation on binary classification
        exp_pred = client.post(
            f"/api/models/versions/{bin_v1_id}/explain-prediction",
            json={"features": {"hours": 8.5, "plan": "pro"}, "method": "auto"},
        )
        assert exp_pred.status_code == 200
        assert exp_pred.json()["explanation"]["method"] in {
            "linear",
            "linear_contribution",
            "perturbation",
            "shap",
        }

        # Step C: Batch CSV upload with explicit column mapping via M11 background worker
        mapped_csv = b"study_hrs,tier\n1.5,basic\n8.5,pro\n"
        insp = client.post(
            f"/api/models/versions/{bin_v1_id}/batch-predict/inspect",
            files={"file": ("mapped.csv", mapped_csv, "text/csv")},
        )
        assert insp.status_code == 200
        assert insp.json()["ready_without_mapping"] is False

        batch_sub = client.post(
            f"/api/models/versions/{bin_v1_id}/batch-predict",
            files={"file": ("mapped.csv", mapped_csv, "text/csv")},
            data={
                "column_mapping_json": json.dumps({"study_hrs": "hours", "tier": "plan"}),
                "failure_policy": "strict",
                "include_input_columns": "true",
                "background": "true",
            },
        )
        assert batch_sub.status_code in {200, 201, 202}
        batch_id = batch_sub.json()["id"]
        assert batch_sub.json()["background_job_id"] is not None

        # Poll background batch job to completion
        deadline = time.monotonic() + 20.0
        status_data = {}
        while time.monotonic() < deadline:
            st = client.get(f"/api/predictions/{batch_id}/status")
            assert st.status_code == 200
            status_data = st.json()
            if status_data["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.15)
        assert status_data["status"] == "completed"
        assert status_data["successful_row_count"] == 2

        # Step D: Batch XLSX upload (synchronous)
        xlsx_buf = io.BytesIO()
        pd.DataFrame({"hours": [2.0, 9.0], "plan": ["basic", "pro"]}).to_excel(
            xlsx_buf, index=False
        )
        xlsx_batch = client.post(
            f"/api/models/versions/{bin_v1_id}/batch-predict",
            files={
                "file": (
                    "batch.xlsx",
                    xlsx_buf.getvalue(),
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
            data={"background": "false"},
        )
        assert xlsx_batch.status_code in {200, 201}
        assert xlsx_batch.json()["successful_row_count"] == 2

        # Step E: Portable ZIP export + checksums.json check + REAL standalone examples/predict.py execution!
        zip_exp = client.post(
            f"/api/models/versions/{bin_v1_id}/exports",
            json={"export_format": "openautoml_package", "background": False},
        )
        assert zip_exp.status_code in {200, 201}
        zip_exp_id = zip_exp.json()["id"]
        assert zip_exp.json()["parity_verification"]["status"] == "verified"

        zip_dl = client.get(f"/api/model-exports/{zip_exp_id}/download")
        assert zip_dl.status_code == 200

        extract_dir = tmp_path / "extracted_pkg"
        extract_dir.mkdir()
        with zipfile.ZipFile(io.BytesIO(zip_dl.content), "r") as zf:
            zf.extractall(extract_dir)
            checksums = json.loads(zf.read("OpenAutoML-Model/checksums.json").decode("utf-8"))
        pkg_dir = extract_dir / "OpenAutoML-Model"
        assert checksums["algorithm"] == "sha256"
        for rel_path, expected_sha in checksums["files"].items():
            actual_sha = hashlib.sha256((extract_dir / rel_path).read_bytes()).hexdigest()
            assert actual_sha == expected_sha

        # Execute the generated standalone examples/predict.py script against the extracted package!
        backend_root = Path(__file__).resolve().parents[1]
        env_vars = {"PYTHONPATH": str(backend_root), "PATH": ""}
        proc = subprocess.run(  # noqa: S603
            [sys.executable, str(pkg_dir / "examples" / "predict.py")],
            cwd=str(pkg_dir),
            env=env_vars,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, (
            f"predict.py failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
        )
        assert "Predicted class:" in proc.stdout
        assert "Probabilities:" in proc.stdout

        # Mutate preferred alias to v2 before restart
        reg = ModelRegistryService(db_manager=db, storage_service=storage)
        reg.transition_version_lifecycle(bin_v2_id, target_state="preferred", reason="Promote v2")

    # Step F: Full FastAPI application restart on same SQLite DB & storage
    app2 = create_app(settings=settings)
    with TestClient(app2) as client2:
        # Prediction history persists & still points to immutable v1 despite preferred moving to v2!
        hist = client2.get("/api/predictions", params={"limit": 20, "offset": 0})
        assert hist.status_code == 200
        ids = {item["id"]: item for item in hist.json()["items"]}
        assert single_pred_id in ids
        assert batch_id in ids
        assert ids[batch_id]["model_version_id"] == bin_v1_id

        # Model export persists & SHA-256 verified download still works after restart
        exp_after = client2.get(f"/api/model-exports/{zip_exp_id}")
        assert exp_after.status_code == 200
        assert exp_after.json()["model_version_id"] == bin_v1_id
        dl_after = client2.get(f"/api/model-exports/{zip_exp_id}/download")
        assert dl_after.status_code == 200
        assert len(dl_after.content) > 100
