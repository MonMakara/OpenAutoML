"""Integration tests for Milestone 13 local prediction & model export REST APIs (Steps 9 & 22)."""

from __future__ import annotations

import io
from pathlib import Path
import time
import zipfile

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES


def _train_and_register_model(client: TestClient) -> tuple[str, str]:
    rows = ["hours,attendance,result"] + [
        f"{i * 0.5:.2f},{50 + (i % 10) * 5},{'Pass' if i >= 30 else 'Fail'}" for i in range(60)
    ]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")
    ds_id = client.post(
        "/api/datasets/upload", files={"file": ("students.csv", csv_bytes, "text/csv")}
    ).json()["id"]
    exp_id = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds_id,
            "config": {
                "name": "Student Pass Exp",
                "target_column": "result",
                "problem_type": "binary_classification",
                "selected_features": ["hours", "attendance"],
                "cross_validation": {
                    "enabled": True,
                    "strategy": "stratified_kfold",
                    "n_splits": 3,
                    "random_state": 42,
                },
                "metrics": {"primary_metric": "accuracy"},
            },
        },
    ).json()["id"]
    assert client.post(f"/api/experiments/{exp_id}/split").status_code in (200, 201)
    run_id = client.post(
        "/api/training/runs",
        json={
            "experiment_id": exp_id,
            "config": {
                "name": "Student LR",
                "profile": "custom",
                "include_baseline": False,
                "candidates": [{"model_id": "logistic_regression"}],
            },
        },
    ).json()["id"]
    for _ in range(120):
        if (
            client.get(f"/api/training/runs/{run_id}/status").json()["status"]
            in TERMINAL_RUN_STATUSES
        ):
            break
        time.sleep(0.15)
    cand_id = client.get(f"/api/training/runs/{run_id}/candidates").json()[0]["id"]
    art_id = client.post(
        f"/api/training/runs/{run_id}/refit", json={"candidate_id": cand_id}
    ).json()["id"]
    rm = client.post(
        "/api/models/registry",
        json={
            "name": "Student Classifier",
            "problem_type": "binary_classification",
            "target_column": "result",
            "initial_artifact_id": art_id,
            "initial_artifact_source": "training",
        },
    ).json()
    mv_id = rm["latest_version"]["id"]
    client.patch(
        f"/api/models/versions/{mv_id}/lifecycle",
        json={"target_state": "preferred", "reason": "Select for inference"},
    )
    return rm["id"], mv_id


def test_local_prediction_batch_explanations_and_model_export_api_flow(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'api_m13.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)

    with TestClient(create_app(settings)) as client:
        rm_id, mv_id = _train_and_register_model(client)

        # 1. Input schema excludes target & provides synthetic example
        r = client.get(f"/api/models/versions/{mv_id}/input-schema")
        assert r.status_code == 200
        schema_doc = r.json()
        assert [f["name"] for f in schema_doc["original_input_features"]] == ["hours", "attendance"]
        assert "result" not in schema_doc["synthetic_example"]

        # 2. Single prediction by version ID + preferred alias + validation error
        r = client.post(
            f"/api/models/versions/{mv_id}/predict",
            json={"features": {"hours": 25.0, "attendance": 90}},
        )
        assert r.status_code == 200, r.text
        pred = r.json()
        assert pred["prediction"] == "Pass"
        assert set(pred["probabilities"].keys()) == {"Fail", "Pass"}
        assert pred["prediction_id"]

        r_alias = client.post(
            f"/api/models/registry/{rm_id}/predict",
            json={"features": {"hours": 2.0, "attendance": 55}},
        )
        assert r_alias.status_code == 200
        assert r_alias.json()["model_version_id"] == mv_id
        assert r_alias.json()["resolution_source"] == "preferred_alias"

        r_bad = client.post(
            f"/api/models/versions/{mv_id}/predict",
            json={"features": {"hours": "not-a-number", "attendance": 80}},
        )
        assert r_bad.status_code == 422

        # 3. Local prediction explanation
        r_xai = client.post(
            f"/api/models/versions/{mv_id}/explain-prediction",
            json={"features": {"hours": 25.0, "attendance": 90}},
        )
        assert r_xai.status_code == 200, r_xai.text
        assert r_xai.json()["explanation"]["predicted_class"] == "Pass"

        # 4. Batch inspect + M11 background batch prediction + results + CSV/XLSX download
        batch_csv = b"hours,attendance\n2.0,55\nbad_val,60\n24.0,90\n"
        r_ins = client.post(
            f"/api/models/versions/{mv_id}/batch-predict/inspect",
            files={"file": ("score.csv", batch_csv, "text/csv")},
        )
        assert r_ins.status_code == 200 and r_ins.json()["ready_without_mapping"] is True

        r_batch = client.post(
            f"/api/models/versions/{mv_id}/batch-predict",
            files={"file": ("score.csv", batch_csv, "text/csv")},
            data={
                "failure_policy": "partial",
                "include_input_columns": "true",
                "background": "true",
            },
        )
        assert r_batch.status_code == 201, r_batch.text
        batch_id = r_batch.json()["id"]
        assert r_batch.json()["background_job_id"] is not None

        for _ in range(120):
            st = client.get(f"/api/predictions/{batch_id}/status").json()["status"]
            if st in {"completed", "partially_completed", "failed", "cancelled"}:
                break
            time.sleep(0.15)
        st_doc = client.get(f"/api/predictions/{batch_id}/status").json()
        assert st_doc["status"] == "partially_completed"
        assert st_doc["successful_row_count"] == 2
        assert st_doc["failed_row_count"] == 1

        res_page = client.get(f"/api/predictions/{batch_id}/results").json()
        assert [row["row_index"] for row in res_page["rows"]] == [0, 1, 2]

        dl_csv = client.get(f"/api/predictions/{batch_id}/download", params={"format": "csv"})
        assert dl_csv.status_code == 200
        assert dl_csv.headers["x-content-type-options"] == "nosniff"
        assert "attachment" in dl_csv.headers["content-disposition"]

        # 5. Export formats, integration examples, M11 background model export & ZIP download
        r_fmts = client.get(f"/api/models/versions/{mv_id}/export-formats")
        assert r_fmts.status_code == 200
        assert len(r_fmts.json()["formats"]) == 4

        r_ex = client.get(f"/api/models/versions/{mv_id}/integration-examples")
        assert r_ex.status_code == 200 and "predict.py" in r_ex.json()["examples"]

        r_exp = client.post(
            f"/api/models/versions/{mv_id}/exports",
            json={"export_format": "openautoml_package", "background": True},
        )
        assert r_exp.status_code == 201, r_exp.text
        export_id = r_exp.json()["id"]
        assert r_exp.json()["background_job_id"] is not None

        for _ in range(120):
            exp_doc = client.get(f"/api/model-exports/{export_id}").json()
            if exp_doc["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.15)
        assert exp_doc["status"] == "completed"
        assert exp_doc["parity_verification"]["status"] == "verified"

        dl_zip = client.get(f"/api/model-exports/{export_id}/download")
        assert dl_zip.status_code == 200
        assert dl_zip.headers["x-content-type-options"] == "nosniff"
        with zipfile.ZipFile(io.BytesIO(dl_zip.content), "r") as zf:
            assert "OpenAutoML-Model/model/fitted_pipeline.joblib" in zf.namelist()

        # 6. History listing & deletion
        assert client.get("/api/predictions").json()["total"] >= 3
        assert client.get("/api/model-exports").json()["total"] == 1
        assert client.delete(f"/api/predictions/{batch_id}").status_code == 200
        assert client.delete(f"/api/model-exports/{export_id}").status_code == 200
        assert client.get(f"/api/predictions/{batch_id}").status_code == 404
