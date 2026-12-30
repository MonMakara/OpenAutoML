"""ML reliability audit (15 leakage/correctness invariants) & 20-step E2E workflow verification."""

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.preprocessing.config import PreprocessingConfig, PreprocessingStepConfig
from app.ml_engine.preprocessing.pipeline_builder import (
    build_preprocessing_pipeline,
    prepare_training_rows,
)
from app.ml_engine.preprocessing.preview import generate_preprocessing_preview


def test_ml_reliability_leakage_prevention_and_reproducibility_across_shifted_splits() -> None:
    # Intentionally distinct train vs test distributions to expose any leakage immediately.
    train_df = pd.DataFrame(
        {
            "x": [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, np.nan, 10.0, 22.0, 24.0],
            "cat": ["A", "A", "A", "A", "B", "B", "B", "A", "rare1", "rare2"],
            "y": [0, 1, 0, 1, 0, 1, 0, 0, 1, None],
        }
    )
    test_df = pd.DataFrame(
        {
            "x": [5000.0, np.nan, 15.0],
            "cat": ["UnseenCat", "A", "rare1"],
            "y": [1, 0, 1],
        }
    )
    train_snap = train_df.copy(deep=True)
    test_snap = test_df.copy(deep=True)

    cfg = PreprocessingConfig(
        name="Leakage Audit Pipeline",
        target_column="y",
        steps=[
            PreprocessingStepConfig(id="s1", category="duplicates", operation="drop_duplicates"),
            PreprocessingStepConfig(
                id="s2", category="missing_values", operation="drop_missing_target"
            ),
            PreprocessingStepConfig(
                id="s3", category="missing_values", operation="impute_median", columns=["x"]
            ),
            PreprocessingStepConfig(
                id="s4",
                category="outliers",
                operation="iqr_clip",
                columns=["x"],
                params={"multiplier": 1.5},
            ),
            PreprocessingStepConfig(
                id="s5",
                category="feature_engineering",
                operation="rare_category_group",
                columns=["cat"],
                params={"min_frequency_pct": 25.0, "other_label": "Other"},
            ),
            PreprocessingStepConfig(
                id="s6", category="encoding", operation="one_hot_encode", columns=["cat"]
            ),
            PreprocessingStepConfig(
                id="s7", category="scaling", operation="standard_scale", columns=["x"]
            ),
        ],
    )

    # Preview must be completely isolated from future training pipelines.
    combined = pd.concat([train_df, test_df], ignore_index=True)
    preview = generate_preprocessing_preview(combined, cfg)
    assert preview["exploratory_preview_only"] is True

    # Stage A training row preparation keeps X and y strictly aligned and never drops test rows.
    X_train, y_train, _ = prepare_training_rows(train_df, cfg)
    assert len(X_train) == 8  # 1 exact duplicate + 1 missing target removed
    assert y_train is not None and list(X_train.index) == list(y_train.index)

    # Fit ONLY on training data.
    pipe = build_preprocessing_pipeline(cfg)
    X_train_proc = pipe.fit_transform(X_train, y_train)

    X_test = test_df.drop(columns=["y"])
    X_test_proc = pipe.transform(X_test)
    assert len(X_test_proc) == 3  # test rows NEVER dropped
    assert list(X_test_proc.columns) == list(X_train_proc.columns) == pipe.get_feature_names_out()

    # Verify zero NaN/Inf in numeric transformed test output.
    assert np.all(np.isfinite(X_test_proc.to_numpy(dtype=float)))

    # Verify test extreme value 5000.0 was clipped to training upper IQR fence BEFORE scaling
    # (so scaled value stays bounded, NOT driven by 5000.0!).
    assert X_test_proc["x"].iloc[0] < 5.0

    # Verify JSON config round-trip produces bit-for-bit identical output.
    cfg_reloaded = PreprocessingConfig.model_validate_json(cfg.model_dump_json())
    pipe2 = build_preprocessing_pipeline(cfg_reloaded).fit(X_train, y_train)
    pd.testing.assert_frame_equal(X_test_proc, pipe2.transform(X_test))

    # Original DataFrames completely untouched.
    pd.testing.assert_frame_equal(train_df, train_snap)
    pd.testing.assert_frame_equal(test_df, test_snap)


def test_complete_20_step_end_to_end_workflow_with_app_restart(tmp_path: Path) -> None:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'e2e_m4.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=storage_dir, database_url=db_url)

    csv_bytes = (
        b"age,income,city,signup_date,churn\n"
        b"25,50000,Austin,2025-01-01,no\n"
        b"30,60000,Denver,2025-02-01,yes\n"
        b",70000,Austin,2025-03-01,no\n"
        b"45,90000,Boston,2025-04-01,no\n"
        b"25,50000,Austin,2025-01-01,no\n"
        b"50,120000,Denver,2025-05-01,yes\n"
    )

    # First application lifecycle: upload -> preview -> EDA -> recommend -> customize -> preview -> save -> export
    app1 = create_app(settings)
    with TestClient(app1, raise_server_exceptions=False) as client:
        up = client.post(
            "/api/datasets/upload",
            files={"file": ("workflow.csv", csv_bytes, "text/csv")},
        )
        assert up.status_code == 201
        ds_id = up.json()["id"]

        stored_file = list((storage_dir / "datasets").glob("*"))[0]
        sha_before = hashlib.sha256(stored_file.read_bytes()).hexdigest()

        assert client.get(f"/api/datasets/{ds_id}/preview").status_code == 200
        assert client.get(f"/api/datasets/{ds_id}/eda/overview").status_code == 200
        assert client.get(f"/api/datasets/{ds_id}/preprocessing/options").status_code == 200

        recs = client.post(
            f"/api/datasets/{ds_id}/preprocessing/recommendations",
            json={"target_column": "churn"},
        )
        assert recs.status_code == 200
        cfg = recs.json()["suggested_config"]
        cfg["name"] = "Production Starter"
        # Add duplicate removal at start (Stage 20, before missing_values Stage 30).
        cfg["steps"].insert(
            0,
            {
                "id": "custom_dup",
                "category": "duplicates",
                "operation": "drop_duplicates",
                "columns": [],
                "params": {"keep": "first"},
                "enabled": True,
                "name": "Drop exact duplicates",
            },
        )

        val = client.post(
            f"/api/datasets/{ds_id}/preprocessing/validate",
            json={"config": cfg},
        )
        assert val.status_code == 200 and val.json()["valid"] is True

        prev = client.post(
            f"/api/datasets/{ds_id}/preprocessing/preview",
            json={"config": cfg, "display_rows": 5},
        )
        assert prev.status_code == 200
        assert prev.json()["original_summary"]["row_count"] == 6
        assert prev.json()["processed_summary"]["row_count"] == 5
        assert prev.json()["processed_summary"]["missing_cells"] == 0

        saved = client.post(
            f"/api/datasets/{ds_id}/preprocessing/configurations",
            json={"config": cfg},
        )
        assert saved.status_code == 201
        cfg_id = saved.json()["id"]

        exported = client.get(f"/api/preprocessing/configurations/{cfg_id}/export")
        assert exported.status_code == 200
        exported_bytes = exported.content

    # Simulate full application restart with fresh FastAPI + DBManager instance.
    app2 = create_app(settings)
    with TestClient(app2, raise_server_exceptions=False) as client2:
        reloaded = client2.get(f"/api/preprocessing/configurations/{cfg_id}")
        assert reloaded.status_code == 200
        assert reloaded.json()["name"] == "Production Starter"
        assert reloaded.json()["checksum_matches_dataset"] is True

        reimported = client2.post(
            f"/api/datasets/{ds_id}/preprocessing/configurations/import",
            files={"file": ("prod.json", exported_bytes, "application/json")},
        )
        assert reimported.status_code == 200
        assert reimported.json()["ready_to_save"] is True

    # Verify original dataset file on disk is bit-for-bit untouched.
    assert hashlib.sha256(stored_file.read_bytes()).hexdigest() == sha_before
