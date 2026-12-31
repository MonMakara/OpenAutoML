"""Step 27: Security audit and CPU performance benchmarks for Explainable AI (XAI)."""

import ast
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.main import create_app
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.data_selection import select_explanation_data
from app.ml_engine.explainability.evaluation_integration import build_evaluation_alignment
from app.ml_engine.explainability.exceptions import ExplainabilityDataError
from app.ml_engine.explainability.ice import compute_ice
from app.ml_engine.explainability.local_explanations import explain_local_prediction
from app.ml_engine.explainability.native_importance import compute_native_importance
from app.ml_engine.explainability.partial_dependence import compute_partial_dependence
from app.ml_engine.explainability.permutation import compute_permutation_importance
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES
from app.ml_engine.training.comparison import RefitResult
from app.services.explainability_worker import _redact_paths
from app.services.training_artifact_store import TrainingArtifactStore

XAI_DIR = Path(__file__).resolve().parent.parent / "app" / "ml_engine" / "explainability"
FORBIDDEN_IMPORTS = frozenset(
    {
        "fastapi",
        "starlette",
        "sqlalchemy",
        "alembic",
        "pickle",
        "joblib",
        "subprocess",
        "requests",
        "urllib",
        "socket",
        "http",
    }
)
FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "__import__"})


def test_xai_static_ast_isolation_and_input_bounds(tmp_path: Path) -> None:
    for path in sorted(XAI_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in FORBIDDEN_IMPORTS
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in FORBIDDEN_IMPORTS
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in FORBIDDEN_CALLS

    db_url = f"sqlite:///{tmp_path / 'sec_xai.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=tmp_path / "storage", database_url=db_url))
    with TestClient(app) as client:
        # Oversized computational bounds rejected with 422
        assert (
            client.post(
                "/api/explainability/runs",
                json={"artifact_id": "a1", "background_sample_size": 5000},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/explainability/runs",
                json={"artifact_id": "a1", "permutation_repeats": 200},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/explainability/runs",
                json={"artifact_id": "a1", "pdp_grid_resolution": 500},
            ).status_code
            == 422
        )
        # Traversal / SQLi run_id safely returns 404
        assert client.get("/api/explainability/runs/..%2F..%2Fetc%2Fpasswd").status_code in (
            404,
            422,
        )
        assert client.get("/api/explainability/runs/' OR '1'='1").status_code == 404


def test_xai_cpu_performance_benchmark_400x8(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_rows, n_feats = 400, 8
    X = rng.normal(0.0, 1.0, size=(n_rows, n_feats))
    y_num = (X[:, 0] + 0.7 * X[:, 1] > 0).astype(int)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(n_feats)])
    df["target"] = ["yes" if v == 1 else "no" for v in y_num]

    lm = TargetLabelManager(problem_type="binary_classification").fit(df["target"])
    spec = DEFAULT_MODEL_REGISTRY.get("random_forest_classifier")
    pipe = ClassificationTrainingPipeline(
        estimator=RandomForestClassifier(n_estimators=20, random_state=42),
        model_spec=spec,
        selected_features=[f"f{i}" for i in range(n_feats)],
        target_column="target",
    )
    pipe.fit(df[[f"f{i}" for i in range(n_feats)]], lm.transform(df["target"]))

    store = TrainingArtifactStore(LocalStorageService(tmp_path / "storage"))
    stored = store.save_refit_artifact(
        RefitResult(
            model_id="random_forest_classifier",
            display_name=spec.display_name,
            label=spec.display_name,
            fitted_pipeline=pipe,
            label_manager=lm,
            label_mapping=lm.to_dict(),
            input_features=pipe.input_features_,
            output_features=pipe.output_features_,
            effective_hyperparameters={},
            applied_adjustments=[],
            warnings=[],
            refit_partitions_used=["train"],
            refit_row_count=300,
            held_out_test_row_count=100,
            resampling_summary=None,
            fit_duration_seconds=0.05,
        ),
        training_run_id="r-bench",
        candidate_id="c-bench",
        experiment_id="e-bench",
        dataset_id="d-bench",
        dataset_checksum="chk",
        split_id="s-bench",
    )
    ctx = build_artifact_context(
        store.load_verified_artifact(
            storage_key=stored.storage_key, expected_sha256=stored.sha256_checksum
        )
    )
    manifest = {
        "train_indices": list(range(240)),
        "validation_indices": list(range(240, 320)),
        "test_indices": list(range(320, 400)),
    }
    sel = select_explanation_data(
        df, ctx, manifest, background_sample_size=100, explain_sample_size=80
    )

    t0 = time.monotonic()
    compute_native_importance(ctx)
    compute_permutation_importance(ctx, sel, metric="f1", n_repeats=3, random_state=42)
    compute_partial_dependence(ctx, sel, features=["f0"], grid_resolution=10)
    compute_ice(ctx, sel, feature="f0", grid_resolution=10, max_curves=20)
    explain_local_prediction(
        ctx, df.iloc[[250]][[f"f{i}" for i in range(n_feats)]], sel.background_X
    )
    elapsed = time.monotonic() - t0
    print(f"[M10 BENCH] 400x8 RF (native + perm3 + PDP10 + ICE20 + local): {elapsed:.3f}s")
    assert elapsed < 10.0


def test_integration_review_regressions_headers_lineage_redaction_disjoint_and_orientation(
    tmp_path: Path,
) -> None:
    """Regression tests for M10 independent review findings (headers, lineage, redaction, ML)."""
    import pytest

    # 1. Worker path redaction scrubs storage_dir and arbitrary OS paths
    redacted = _redact_paths(
        f"Failed loading {tmp_path / 'storage' / 'models' / 'x.joblib'} from /home/secret/file.py",
        tmp_path / "storage",
    )
    assert str(tmp_path) not in redacted
    assert "/home/secret" not in redacted

    # 2. M9 threshold_score_type key is honored by evaluation_integration
    ev_ctx, warns = build_evaluation_alignment(
        evaluation_id="ev-1",
        evaluation_source="held_out_test",
        primary_metric="f1",
        primary_metric_value=0.91,
        threshold_config={"decision_threshold": 0.35, "threshold_score_type": "decision_score"},
        calibration_config={"calibration_method": "sigmoid"},
    )
    assert ev_ctx["threshold_score_type"] == "decision_score"
    assert ev_ctx["custom_threshold_active"] is True
    assert any("decision_score" in w for w in warns)

    # 3. Overlapping train/test manifest rejected & binary decision_function PDP orientation
    df = pd.DataFrame(
        {
            "x1": np.linspace(-3.0, 3.0, 30),
            "x2": np.linspace(3.0, -3.0, 30),
            "y": ["no"] * 15 + ["yes"] * 15,
        }
    )
    lm = TargetLabelManager(problem_type="binary_classification", positive_label="yes").fit(df["y"])
    svc_spec = DEFAULT_MODEL_REGISTRY.get("svc")
    svc_pipe = ClassificationTrainingPipeline(
        estimator=SVC(kernel="linear", probability=False),
        model_spec=svc_spec,
        selected_features=["x1", "x2"],
        target_column="y",
    )
    svc_pipe.fit(df.iloc[:20][["x1", "x2"]], lm.transform(df.iloc[:20]["y"]))
    store = TrainingArtifactStore(LocalStorageService(tmp_path / "svc_store"))
    stored = store.save_refit_artifact(
        RefitResult(
            model_id="svc",
            display_name=svc_spec.display_name,
            label=svc_spec.display_name,
            fitted_pipeline=svc_pipe,
            label_manager=lm,
            label_mapping=lm.to_dict(),
            input_features=svc_pipe.input_features_,
            output_features=svc_pipe.output_features_,
            effective_hyperparameters={},
            applied_adjustments=[],
            warnings=[],
            refit_partitions_used=["train"],
            refit_row_count=20,
            held_out_test_row_count=10,
            resampling_summary=None,
            fit_duration_seconds=0.01,
        ),
        training_run_id="r-svc",
        candidate_id="c-svc",
        experiment_id="e-svc",
        dataset_id="d-svc",
        dataset_checksum="chk-svc",
        split_id="s-svc",
    )
    ctx_svc = build_artifact_context(
        store.load_verified_artifact(
            storage_key=stored.storage_key, expected_sha256=stored.sha256_checksum
        )
    )
    leaky_manifest = {
        "train_indices": [0, 1, 2, 20],
        "validation_indices": [3, 4],
        "test_indices": [20, 21, 22],
    }
    with pytest.raises(ExplainabilityDataError, match="overlapping"):
        select_explanation_data(df, ctx_svc, leaky_manifest)

    clean_manifest = {
        "train_indices": list(range(0, 20)),
        "validation_indices": list(range(20, 25)),
        "test_indices": list(range(25, 30)),
    }
    sel_svc = select_explanation_data(df, ctx_svc, clean_manifest)
    pdp_pos = compute_partial_dependence(
        ctx_svc, sel_svc, features=["x1"], grid_resolution=5, target_class="yes"
    )
    pdp_neg = compute_partial_dependence(
        ctx_svc, sel_svc, features=["x1"], grid_resolution=5, target_class="no"
    )
    assert np.allclose(
        pdp_pos["average_predictions"],
        [-v for v in pdp_neg["average_predictions"]],
        atol=1e-5,
    )

    # 4. API regressions: feature_lineage exposed, CSP/nosniff/no-store headers, tampered artifact
    db_url = f"sqlite:///{tmp_path / 'xai_reg.db'}"
    storage_dir = tmp_path / "api_storage"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))
    rows = ["f1,f2,target"] + [
        f"{float(i)},{float(i % 4)},{'yes' if i >= 15 else 'no'}" for i in range(30)
    ]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    with TestClient(app, raise_server_exceptions=False) as client:
        ds_id = client.post(
            "/api/datasets/upload", files={"file": ("reg_sec.csv", csv_bytes, "text/csv")}
        ).json()["id"]
        exp_id = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "Reg Sec Exp",
                    "target_column": "target",
                    "problem_type": "binary_classification",
                    "selected_features": ["f1", "f2"],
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
        client.post(f"/api/experiments/{exp_id}/split")
        tr_id = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_id,
                "config": {
                    "name": "Reg Sec Train",
                    "profile": "custom",
                    "include_baseline": False,
                    "candidates": [{"model_id": "logistic_regression"}],
                },
            },
        ).json()["id"]
        for _ in range(100):
            if (
                client.get(f"/api/training/runs/{tr_id}/status").json()["status"]
                in TERMINAL_RUN_STATUSES
            ):
                break
            time.sleep(0.15)
        cand_id = client.get(f"/api/training/runs/{tr_id}/results").json()["candidates"][0]["id"]
        art_id = client.post(
            f"/api/training/runs/{tr_id}/refit",
            json={"candidate_id": cand_id, "include_validation_in_refit": False},
        ).json()["id"]

        run_resp = client.post(
            "/api/explainability/runs",
            json={"artifact_id": art_id, "methods": ["linear_coefficients"]},
        )
        assert run_resp.status_code == 201
        body = run_resp.json()
        assert len(body["feature_lineage"]) >= 2
        xai_id = body["run_id"]

        html_rep = client.get(f"/api/explainability/runs/{xai_id}/export?format=html")
        assert html_rep.status_code == 200
        assert html_rep.headers.get("x-content-type-options") == "nosniff"
        assert html_rep.headers.get("cache-control") == "no-store"
        assert "default-src 'none'" in (html_rep.headers.get("content-security-policy") or "")

        # Tamper artifact on disk -> rejected with 409 & zero host path leakage
        for jf in (storage_dir / "models").rglob("*.joblib"):
            jf.write_bytes(b"TAMPERED_MODEL_BYTES")
        tampered = client.post(
            "/api/explainability/runs",
            json={"artifact_id": art_id, "methods": ["linear_coefficients"]},
        )
        assert tampered.status_code == 409
        assert str(storage_dir) not in tampered.text
        assert str(tmp_path) not in tampered.text
        # Keep LogisticRegression import used for readability check
        assert LogisticRegression is not None
