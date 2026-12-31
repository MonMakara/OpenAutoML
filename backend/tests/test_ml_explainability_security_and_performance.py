"""Step 27: Security audit and CPU performance benchmarks for Explainable AI (XAI)."""

import ast
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.main import create_app
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.data_selection import select_explanation_data
from app.ml_engine.explainability.ice import compute_ice
from app.ml_engine.explainability.local_explanations import explain_local_prediction
from app.ml_engine.explainability.native_importance import compute_native_importance
from app.ml_engine.explainability.partial_dependence import compute_partial_dependence
from app.ml_engine.explainability.permutation import compute_permutation_importance
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult
from app.services.training_artifact_store import TrainingArtifactStore

XAI_DIR = Path(__file__).resolve().parent.parent / "app" / "ml_engine" / "explainability"
FORBIDDEN_IMPORTS = frozenset(
    {"fastapi", "starlette", "sqlalchemy", "alembic", "pickle", "joblib", "subprocess"}
)


def test_xai_static_ast_isolation_and_input_bounds(tmp_path: Path) -> None:
    for path in sorted(XAI_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in FORBIDDEN_IMPORTS
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in FORBIDDEN_IMPORTS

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
