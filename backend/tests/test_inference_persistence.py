"""Tests for Alembic migration 0010 and privacy-aware inference persistence (Step 12)."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect

from app.core.database import DatabaseManager
from app.core.storage import LocalStorageService
from app.models.inference import ModelExport, PredictionRun
from app.repositories.inference_repository import SQLAlchemyInferenceRepository


def _alembic_cfg(db_url: str) -> Config:
    backend_dir = Path(__file__).resolve().parents[1]
    cfg = Config(str(backend_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_dir / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


def test_alembic_0010_migration_roundtrip_and_privacy_aware_repository(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'm13_persist.db'}"
    cfg = _alembic_cfg(db_url)

    # Upgrade to 0009, then 0010, downgrade to 0009, re-upgrade to head (0010)
    command.upgrade(cfg, "0009_create_lifecycle_and_registry_tables")
    command.upgrade(cfg, "head")

    db = DatabaseManager(db_url)
    tables = set(inspect(db.engine).get_table_names())
    assert {"prediction_runs", "model_exports"}.issubset(tables)

    storage = LocalStorageService(base_dir=tmp_path / "storage")
    storage.ensure_directories()
    res_key, _ = storage.save_bytes("reports", b'{"rows":[]}', ".json")
    exp_key, _ = storage.save_bytes("reports", b"zip-bytes", ".zip")

    with db.session_scope() as session:
        repo = SQLAlchemyInferenceRepository(session)
        pr = repo.create_prediction_run(
            PredictionRun(
                artifact_id="art-1",
                artifact_source="training",
                artifact_checksum="a" * 64,
                problem_type="binary_classification",
                target_column="y",
                prediction_mode="single",
                status="completed",
                input_row_count=1,
                valid_row_count=1,
                successful_row_count=1,
                result_storage_key=res_key,
            )
        )
        assert pr.retain_raw_inputs is False
        pub_pr = repo.prediction_to_public_dict(pr, storage=storage)
        assert "result_storage_key" not in pub_pr
        assert "input_storage_key" not in pub_pr
        assert pub_pr["result_available"] is True
        assert (
            pub_pr["retention_policy"]["single_prediction_raw_inputs"] == "not_retained_by_default"
        )

        me = repo.create_model_export(
            ModelExport(
                artifact_id="art-1",
                artifact_source="training",
                artifact_checksum="a" * 64,
                export_format="openautoml_package",
                status="completed",
                storage_key=exp_key,
                download_filename="model_v1.zip",
                file_size_bytes=9,
                sha256_checksum="b" * 64,
            )
        )
        pub_me = repo.export_to_public_dict(me, storage=storage)
        assert "storage_key" not in pub_me
        assert pub_me["download_available"] is True

        # Deletion removes both DB records and stored files safely
        assert repo.delete_prediction_run(pr.id, storage=storage) is True
        assert repo.delete_model_export(me.id, storage=storage) is True
        assert storage.exists("reports", res_key) is False
        assert storage.exists("reports", exp_key) is False

    db.dispose()
    command.downgrade(cfg, "0009_create_lifecycle_and_registry_tables")
    command.upgrade(cfg, "head")
