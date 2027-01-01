"""Security & privacy audit regression tests for Milestone 13 inference & exports (Step 31)."""

from __future__ import annotations

import ast
import hashlib
import io
import json
from pathlib import Path
import zipfile

from fastapi.testclient import TestClient
import openpyxl
import pandas as pd
from sklearn.linear_model import LogisticRegression

from app.core.config import Settings
from app.core.database import Base, DatabaseManager
from app.core.storage import LocalStorageService
from app.lifecycle.model_registry import ModelRegistryService
from app.main import create_app
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.models.inference import PredictionRun
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun
from app.services.training_artifact_store import ClassificationArtifactStore


def _build_security_app(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'sec.db'}",
        storage_dir=tmp_path / "storage",
    )
    app = create_app(settings=settings)
    db: DatabaseManager = app.state.db_manager
    Base.metadata.create_all(db.engine)
    storage: LocalStorageService = app.state.storage_service
    storage.ensure_directories()
    store = ClassificationArtifactStore(storage)

    df = pd.DataFrame(
        {
            "score": [1.0, 2.0, 3.0, 8.0, 9.0, 10.0],
            "note": [
                "PRIVATE_TRAIN_ROW_1",
                "PRIVATE_TRAIN_ROW_2",
                "PRIVATE_TRAIN_ROW_1",
                "PRIVATE_TRAIN_ROW_2",
                "PRIVATE_TRAIN_ROW_1",
                "PRIVATE_TRAIN_ROW_2",
            ],
            "label": ["Low", "Low", "Low", "High", "High", "High"],
        }
    )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    ds_key, _ = storage.save_bytes("datasets", csv_bytes, ".csv")
    ds_sha = hashlib.sha256(csv_bytes).hexdigest()

    lm = TargetLabelManager(problem_type="binary_classification").fit(df["label"])
    pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=DEFAULT_MODEL_REGISTRY.get("logistic_regression"),
        selected_features=["score", "note"],
        target_column="label",
    )
    pipe.fit(df[["score", "note"]], lm.transform(df["label"]))
    refit = RefitResult(
        model_id="logistic_regression",
        display_name="Logistic Regression",
        label="LR",
        fitted_pipeline=pipe,
        label_manager=lm,
        label_mapping={"classes": [str(c) for c in lm.classes_]},
        input_features=["score", "note"],
        output_features=list(pipe.output_features_),
        effective_hyperparameters={},
        applied_adjustments=[],
        refit_partitions_used=["train"],
        refit_row_count=len(df),
        held_out_test_row_count=0,
        fit_duration_seconds=0.01,
        resampling_summary=None,
        warnings=[],
    )

    with db.session_scope() as session:
        ds = Dataset(
            display_name="Sec DS",
            original_filename="sec.csv",
            storage_key=ds_key,
            file_format="csv",
            file_size_bytes=len(csv_bytes),
            sha256_checksum=ds_sha,
            row_count=len(df),
            column_count=3,
            status="ready",
        )
        session.add(ds)
        session.flush()
        exp = Experiment(
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            name="Sec Exp",
            problem_type="binary_classification",
            target_column="label",
            config_json="{}",
            status="draft",
        )
        session.add(exp)
        session.flush()
        run = TrainingRun(
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id="s-sec",
            name="Sec Run",
            problem_type="binary_classification",
            primary_metric="accuracy",
            run_config_json="{}",
            snapshot_json="{}",
            status="completed",
        )
        session.add(run)
        session.flush()
        cand = TrainingCandidate(
            training_run_id=run.id,
            model_id="logistic_regression",
            display_name="LR",
            label="LR",
            primary_metric_name="accuracy",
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
            split_id="s-sec",
        )
        art = TrainingArtifact(
            training_run_id=run.id,
            candidate_id=cand.id,
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id="s-sec",
            model_id="logistic_regression",
            storage_key=saved.storage_key,
            sha256_checksum=saved.sha256_checksum,
            size_bytes=saved.size_bytes,
            refit_partitions_json='["train"]',
            refit_row_count=len(df),
            held_out_test_row_count=0,
            metadata_json=json.dumps(saved.metadata),
        )
        session.add(art)
        session.flush()
        art_id = art.id
        art_key = saved.storage_key

    reg = ModelRegistryService(db_manager=db, storage_service=storage)
    rm = reg.create_registered_model(
        name="Security Classifier",
        problem_type="binary_classification",
        target_column="label",
        initial_artifact_id=art_id,
        initial_artifact_source="training",
    )
    version_id = rm["versions"][0]["id"]
    return app, db, storage, version_id, art_key, str(tmp_path)


def test_inference_package_ast_security_purity():
    inference_dir = Path(__file__).resolve().parents[1] / "app" / "inference"
    forbidden_modules = {"fastapi", "starlette", "subprocess", "pickle", "shelve"}
    forbidden_calls = {"eval", "exec", "__import__", "system", "popen"}

    for py_file in sorted(inference_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_modules, (
                        f"{py_file.name} imports forbidden module {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_modules, (
                    f"{py_file.name} imports from forbidden module {node.module}"
                )
            elif isinstance(node, ast.Call):
                func_name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else node.func.attr
                    if isinstance(node.func, ast.Attribute)
                    else None
                )
                assert func_name not in forbidden_calls, (
                    f"{py_file.name} calls forbidden function {func_name}"
                )


def test_security_input_validation_privacy_formulas_headers_and_tamper(tmp_path: Path):
    app, db, storage, version_id, art_key, tmp_str = _build_security_app(tmp_path)
    with TestClient(app) as client:
        # 1. Verify no arbitrary model binary upload endpoint exists in OpenAPI
        schema_paths = set(client.get("/openapi.json").json().get("paths", {}).keys())
        assert not any(
            "upload-model" in p or "import-model" in p or "pickle" in p for p in schema_paths
        )

        # 2. Malicious & malformed single-record inputs rejected cleanly (422)
        bad_payloads = [
            {"features": {"score": "not-a-number", "note": "ok"}},
            {"features": {"score": "NaN", "note": "ok"}},
            {"features": {"score": 5.0, "note": "evil\x00nul"}},
            {"features": {"score": 5.0, "note": "A" * 10005}},
            {
                "features": {"score": 5.0, "note": "ok", "unexpected_col": 123},
                "extra_columns_policy": "reject_unknown",
            },
        ]
        for payload in bad_payloads:
            resp = client.post(f"/api/models/versions/{version_id}/predict", json=payload)
            assert resp.status_code == 422
            assert tmp_str not in resp.text
            assert "Traceback" not in resp.text

        # 3. Privacy by default: raw input value NOT persisted in DB when retain_raw_inputs=False
        pii_marker = "SENSITIVE_PII_MARKER_987654"
        ok_resp = client.post(
            f"/api/models/versions/{version_id}/predict",
            json={"features": {"score": 9.0, "note": pii_marker}, "retain_raw_inputs": False},
        )
        assert ok_resp.status_code == 200
        pred_id = ok_resp.json()["prediction_id"]
        with db.session_scope() as session:
            rec = session.get(PredictionRun, pred_id)
            assert rec is not None
            assert rec.retain_raw_inputs is False
            assert pii_marker not in (rec.result_summary_json or "")
            assert pii_marker not in (rec.warnings_summary_json or "")

        # 4. External .pkl/.joblib rejected on batch upload
        bad_batch = client.post(
            f"/api/models/versions/{version_id}/batch-predict",
            files={"file": ("evil.joblib", b"not-a-csv", "application/octet-stream")},
            data={"background": "false"},
        )
        assert bad_batch.status_code in {400, 422}

        # 4b. Malformed CSV returns clean 400/422 (never 500)
        malformed_csv = b"score,note\n1.0,ok\n2.0,bad,extra_unquoted_col\n"
        bad_csv_resp = client.post(
            f"/api/models/versions/{version_id}/batch-predict",
            files={"file": ("broken.csv", malformed_csv, "text/csv")},
            data={"background": "false"},
        )
        assert bad_csv_resp.status_code in {400, 422}

        # 5. CSV & XLSX spreadsheet formula injection neutralized + safe download headers
        formula_csv = (
            b"score,note\n"
            b"9.0,\"=CMD|' /C calc'!A0\"\n"
            b'2.0,"+SUM(1,1)"\n'
            b'1.5,"-2+3"\n'
            b'8.5,"@HYPERLINK(""http://evil"")"\n'
        )
        batch_resp = client.post(
            f"/api/models/versions/{version_id}/batch-predict",
            files={"file": ("formulas.csv", formula_csv, "text/csv")},
            data={
                "failure_policy": "partial",
                "include_input_columns": "true",
                "background": "false",
            },
        )
        assert batch_resp.status_code in {200, 201, 202}
        batch_id = batch_resp.json()["id"]

        csv_dl = client.get(
            f"/api/predictions/{batch_id}/download",
            params={"format": "csv", "include_input_columns": "true"},
        )
        assert csv_dl.status_code == 200
        assert csv_dl.headers.get("x-content-type-options") == "nosniff"
        assert "no-store" in (csv_dl.headers.get("cache-control") or "")
        assert "attachment" in (csv_dl.headers.get("content-disposition") or "")
        csv_text = csv_dl.text
        assert "'=CMD" in csv_text
        assert "'+SUM(1,1)" in csv_text
        assert "'-2+3" in csv_text
        assert "'@HYPERLINK" in csv_text

        xlsx_dl = client.get(
            f"/api/predictions/{batch_id}/download",
            params={"format": "xlsx", "include_input_columns": "true"},
        )
        assert xlsx_dl.status_code == 200
        wb = openpyxl.load_workbook(io.BytesIO(xlsx_dl.content))
        ws = wb.active
        all_cells = [
            str(cell.value)
            for row in ws.iter_rows(min_row=2)
            for cell in row
            if cell.value is not None
        ]
        assert any(v.startswith("'=CMD") for v in all_cells)
        assert not any(v.startswith("=CMD") for v in all_cells)

        # 6. Exported portable ZIP contains zero host OS paths, zero storage keys, and safe headers
        exp_resp = client.post(
            f"/api/models/versions/{version_id}/exports",
            json={"export_format": "openautoml_package", "background": False},
        )
        assert exp_resp.status_code in {200, 201}
        exp_id = exp_resp.json()["id"]
        exp_dl = client.get(f"/api/model-exports/{exp_id}/download")
        assert exp_dl.status_code == 200
        assert exp_dl.headers.get("x-content-type-options") == "nosniff"
        assert "no-store" in (exp_dl.headers.get("cache-control") or "")
        with zipfile.ZipFile(io.BytesIO(exp_dl.content), "r") as zf:
            for member in zf.namelist():
                if member.endswith((".json", ".md", ".py", ".sh", ".txt")):
                    content = zf.read(member).decode("utf-8", errors="replace")
                    assert tmp_str not in content, f"Host path leaked in {member}"
                    assert art_key not in content, f"Internal storage key leaked in {member}"

        # 7. Archived model blocked by default (409)
        reg = ModelRegistryService(db_manager=db, storage_service=storage)
        reg.transition_version_lifecycle(version_id, target_state="archived", reason="Retiring")
        arch_resp = client.post(
            f"/api/models/versions/{version_id}/predict",
            json={"features": {"score": 5.0, "note": "ok"}},
        )
        assert arch_resp.status_code == 409

        # 8. Tampered .joblib artifact rejected BEFORE deserialization (even after prior cache hit!)
        artifact_path = storage.resolve_safe_path("models", art_key)
        artifact_path.write_bytes(b"TAMPERED_MALICIOUS_BYTES_DO_NOT_UNPICKLE")
        tamper_resp = client.post(
            f"/api/models/versions/{version_id}/predict",
            json={"features": {"score": 5.0, "note": "ok"}, "allow_archived": True},
        )
        assert tamper_resp.status_code in {409, 422, 500}
        assert "integrity" in tamper_resp.text.lower() or "checksum" in tamper_resp.text.lower()
        assert tmp_str not in tamper_resp.text
        assert "Traceback" not in tamper_resp.text
