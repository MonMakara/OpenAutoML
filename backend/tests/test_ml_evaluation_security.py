"""Step 31 security review & hardening regression tests for model evaluation (AML-090)."""

import ast
import io
import json
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.evaluation.reports import neutralize_csv_cell, render_evaluation_report

_FORBIDDEN_IMPORTS = {
    "pickle",
    "joblib",
    "subprocess",
    "fastapi",
    "starlette",
    "sqlalchemy",
    "requests",
    "urllib",
    "socket",
    "http",
}
_FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__"}


def _poll_status(client: TestClient, url: str, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = client.get(url).json()
        if st["status"] in {
            "completed",
            "partially_completed",
            "failed",
            "cancelled",
            "interrupted",
        }:
            return st
        time.sleep(0.15)
    raise TimeoutError(f"Timed out polling {url}")


def test_static_ast_security_audit_of_evaluation_package() -> None:
    """Ensure ml_engine/evaluation has zero forbidden dynamic execution, web, DB, or pickle calls."""
    eval_dir = Path(__file__).resolve().parents[1] / "app" / "ml_engine" / "evaluation"
    py_files = sorted(eval_dir.rglob("*.py"))
    assert len(py_files) >= 15

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in _FORBIDDEN_IMPORTS, (
                        f"Forbidden import '{alias.name}' in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in _FORBIDDEN_IMPORTS, (
                    f"Forbidden from-import '{node.module}' in {py_file.name}"
                )
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in _FORBIDDEN_CALLS, (
                        f"Forbidden call '{node.func.id}' in {py_file.name}"
                    )


def test_report_csv_formula_neutralization_and_html_xss_escaping() -> None:
    """Verify formula cells are neutralized in CSV and untrusted markup is escaped in HTML."""
    for prefix in ("=", "+", "-", "@", "\t", "\r"):
        raw = f"{prefix}CMD|' /C calc'!A0"
        safe = neutralize_csv_cell(raw)
        assert safe.startswith("'"), f"Prefix {prefix!r} was not neutralized"

    ctx = {
        "evaluation_id": "eval_sec_1",
        "evaluation_name": '=HYPERLINK("http://evil","click") <script>alert(1)</script>',
        "experiment_id": "exp_1",
        "experiment_name": "<img src=x onerror=alert(2)>",
        "evaluation_source": "held_out_test",
        "status": "completed",
        "evaluated_at": "2026-12-31T00:00:00Z",
        "dataset_id": "ds_1",
        "dataset_name": "@SUM(A1:A2) <b>dataset</b>",
        "dataset_checksum": "a" * 64,
        "n_observations": 20,
        "unique_observations": 20,
        "problem_type": "binary_classification",
        "target_column": "+target",
        "selected_features": ["x1"],
        "model_id": "logistic_regression",
        "display_name": "-Logistic <script>x</script>",
        "artifact_id": "art_1",
        "artifact_source": "training",
        "metrics": {
            "f1": {
                "value": 0.9,
                "direction": "maximize",
                "available": True,
                "unavailable_reason": "=1+1",
            }
        },
        "hyperparameters": {"note": "<script>bad()</script>"},
        "warnings": ["<svg onload=alert(3)>"],
        "insights": [],
    }
    csv_bytes, _, _ = render_evaluation_report(ctx, report_format="csv")
    csv_text = csv_bytes.decode("utf-8")
    assert "'=1+1" in csv_text
    assert "\n=" not in csv_text

    html_bytes, _, _ = render_evaluation_report(ctx, report_format="html")
    html_text = html_bytes.decode("utf-8")
    assert "<script>" not in html_text
    assert "<img src=x" not in html_text
    assert "<svg onload=" not in html_text
    assert "&lt;script&gt;" in html_text


def test_api_security_invalid_ids_tampered_artifact_incompatible_endpoints_and_no_path_leaks(
    tmp_path: Path,
) -> None:
    """Verify invalid IDs, tampered .joblib SHA-256 rejection, incompatible 422s & headers."""
    db_url = f"sqlite:///{tmp_path / 'eval_sec.db'}"
    storage_dir = tmp_path / "storage"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))

    with TestClient(app, raise_server_exceptions=False) as client:
        # 1. Invalid / traversal / SQLi identifiers rejected cleanly with zero tracebacks
        for bad_id in (
            "../../etc/passwd",
            "not-a-uuid",
            "' OR 1=1 --",
            "00000000-0000-0000-0000-000000000000",
        ):
            r = client.get(f"/api/evaluations/{bad_id}")
            assert r.status_code in (404, 422)
            body = r.text
            assert "Traceback" not in body
            assert str(tmp_path) not in body

        tu = client.get("/api/evaluations/test-usage?dataset_id=../bad&split_id=invalid")
        assert tu.status_code == 422
        assert str(tmp_path) not in tu.text

        # 2. Create real classification + regression artifacts to test tampered artifact & 422s
        rng = np.random.default_rng(11)
        n = 60
        x1 = rng.normal(0, 1, n)
        y_cls = (x1 + rng.normal(0, 0.3, n) > 0).astype(int)
        y_reg = 3.0 * x1 + 5.0 + rng.normal(0, 0.2, n)
        buf = io.BytesIO()
        pd.DataFrame({"x1": x1, "y_cls": y_cls, "y_reg": y_reg}).to_csv(buf, index=False)
        ds_id = client.post(
            "/api/datasets/upload",
            files={"file": ("sec_ds.csv", buf.getvalue(), "text/csv")},
        ).json()["id"]

        # Classification experiment + refit
        exp_cls = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "Sec Cls",
                    "target_column": "y_cls",
                    "problem_type": "binary_classification",
                    "selected_features": ["x1"],
                    "split": {"strategy": "stratified", "test_size": 0.2, "random_state": 42},
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "stratified_kfold",
                        "n_splits": 3,
                    },
                    "metrics": {"primary_metric": "f1"},
                },
            },
        ).json()["id"]
        client.post(f"/api/experiments/{exp_cls}/split")
        tr_cls = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_cls,
                "config": {
                    "name": "Sec Cls Train",
                    "profile": "custom",
                    "include_baseline": False,
                    "candidates": [{"model_id": "logistic_regression", "hyperparameters": {}}],
                },
            },
        ).json()["id"]
        assert _poll_status(client, f"/api/training/runs/{tr_cls}/status")["status"] == "completed"
        cand_cls = client.get(f"/api/training/runs/{tr_cls}/results").json()["candidates"][0]["id"]
        art_cls = client.post(
            f"/api/training/runs/{tr_cls}/refit",
            json={"candidate_id": cand_cls, "include_validation_in_refit": False},
        ).json()["id"]

        # Complete classification evaluation
        ev_cls = client.post(
            "/api/evaluations",
            json={
                "artifact_id": art_cls,
                "artifact_source": "training",
                "evaluation_source": "held_out_test",
                "confirmed_final_evaluation": True,
            },
        ).json()["id"]
        assert _poll_status(client, f"/api/evaluations/{ev_cls}/status")["status"] == "completed"

        # 3. Incompatible diagnostic endpoint for classification (/residuals -> 422)
        assert client.get(f"/api/evaluations/{ev_cls}/residuals").status_code == 422

        # 4. Zero storage keys or OS paths in API responses or downloaded reports + strict headers
        detail_text = client.get(f"/api/evaluations/{ev_cls}").text
        diag_text = client.get(f"/api/evaluations/{ev_cls}/diagnostics").text
        for payload_text in (detail_text, diag_text):
            assert "diagnostics_storage_key" not in payload_text
            assert "storage_key" not in payload_text
            assert str(storage_dir) not in payload_text
            assert str(tmp_path) not in payload_text

        html_resp = client.get(f"/api/evaluations/{ev_cls}/report?format=html")
        assert html_resp.status_code == 200
        assert html_resp.headers.get("x-content-type-options") == "nosniff"
        assert html_resp.headers.get("cache-control") == "no-store"
        assert "default-src 'none'" in (html_resp.headers.get("content-security-policy") or "")
        assert str(tmp_path) not in html_resp.text

        # 5. Regression experiment + incompatible classification diagnostic endpoints -> 422
        exp_reg = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "Sec Reg",
                    "target_column": "y_reg",
                    "problem_type": "regression",
                    "selected_features": ["x1"],
                    "split": {"strategy": "random", "test_size": 0.2, "random_state": 42},
                    "cross_validation": {"enabled": True, "strategy": "kfold", "n_splits": 3},
                    "metrics": {"primary_metric": "rmse"},
                },
            },
        ).json()["id"]
        client.post(f"/api/experiments/{exp_reg}/split")
        tr_reg = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_reg,
                "config": {
                    "name": "Sec Reg Train",
                    "profile": "custom",
                    "include_baseline": False,
                    "candidates": [{"model_id": "linear_regression", "hyperparameters": {}}],
                },
            },
        ).json()["id"]
        assert _poll_status(client, f"/api/training/runs/{tr_reg}/status")["status"] == "completed"
        cand_reg = client.get(f"/api/training/runs/{tr_reg}/results").json()["candidates"][0]["id"]
        art_reg = client.post(
            f"/api/training/runs/{tr_reg}/refit",
            json={"candidate_id": cand_reg, "include_validation_in_refit": False},
        ).json()["id"]

        ev_reg = client.post(
            "/api/evaluations",
            json={
                "artifact_id": art_reg,
                "artifact_source": "training",
                "evaluation_source": "held_out_test",
                "confirmed_final_evaluation": True,
            },
        ).json()["id"]
        assert _poll_status(client, f"/api/evaluations/{ev_reg}/status")["status"] == "completed"

        for cls_only in (
            "confusion-matrix",
            "roc",
            "precision-recall",
            "calibration",
            "threshold-analysis",
            "errors",
        ):
            r = client.get(f"/api/evaluations/{ev_reg}/{cls_only}")
            assert r.status_code == 422, f"Expected 422 for regression /{cls_only}"

        # 6. Tamper with stored .joblib artifact -> SHA-256 check rejects before joblib.load()
        joblib_files = list((storage_dir / "models").rglob("*.joblib"))
        assert len(joblib_files) >= 1
        for jf in joblib_files:
            jf.write_bytes(b"TAMPERED_PAYLOAD_NOT_A_VALID_JOBLIB")

        # Submit new evaluation on validation_partition (distinct from already-completed held_out)
        # Wait: our split had no validation partition, so submit with a custom decision_threshold
        # or on training_diagnostics to trigger a fresh fingerprint and load the tampered artifact
        tampered_sub = client.post(
            "/api/evaluations",
            json={
                "artifact_id": art_cls,
                "artifact_source": "training",
                "evaluation_source": "training_diagnostics",
                "confirmed_final_evaluation": False,
            },
        )
        assert tampered_sub.status_code == 201
        ev_tampered = tampered_sub.json()["id"]
        st_tampered = _poll_status(client, f"/api/evaluations/{ev_tampered}/status")
        assert st_tampered["status"] == "failed"
        tampered_detail = client.get(f"/api/evaluations/{ev_tampered}").json()
        err_msg = tampered_detail.get("error_message") or ""
        assert err_msg != ""
        assert str(storage_dir) not in err_msg
        assert str(tmp_path) not in err_msg
        assert "Traceback" not in json.dumps(tampered_detail)
