"""Tests for safe portable experiment exports & CSV formula neutralization (AML-120)."""

import json
from pathlib import Path

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.lifecycle.exporter import ExperimentExportService
from app.models.training import TrainingRun
from tests.test_lifecycle_model_registry import _seed_training_artifact


def test_safe_experiment_exports_neutralize_csv_formulas_and_exclude_paths(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'exp_export.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    storage = LocalStorageService(settings.storage_dir)
    storage.ensure_directories()
    db = DatabaseManager(database_url=db_url)

    _seed_training_artifact(db, storage, suffix="ex1")
    with db.session_scope() as session:
        tr = session.get(TrainingRun, "tr-ex1")
        assert tr is not None
        tr.name = "=CMD|' /C calc'!A0"

    svc = ExperimentExportService(db)

    # 1. JSON config export
    cfg_bytes, cfg_media, cfg_name = svc.export_experiment("exp-ex1", export_format="json_config")
    assert cfg_media == "application/json"
    assert cfg_name.endswith(".json")
    cfg_obj = json.loads(cfg_bytes.decode("utf-8"))
    assert "storage_key" not in cfg_bytes.decode("utf-8")
    assert str(tmp_path) not in cfg_bytes.decode("utf-8")
    assert cfg_obj["experiment"]["id"] == "exp-ex1"

    # 2. Reproduction manifest export
    man_bytes, _, _ = svc.export_experiment("exp-ex1", export_format="reproduction_manifest")
    man_obj = json.loads(man_bytes.decode("utf-8"))
    assert len(man_obj["manifest_sha256"]) == 64

    # 3. Formula-safe CSV export
    csv_bytes, csv_media, csv_name = svc.export_experiment("exp-ex1", export_format="csv_metrics")
    assert csv_media.startswith("text/csv")
    assert csv_name.endswith(".csv")
    csv_text = csv_bytes.decode("utf-8")
    assert "'=CMD|" in csv_text

    # 4. Markdown export
    md_bytes, md_media, md_name = svc.export_experiment("exp-ex1", export_format="markdown")
    assert md_media.startswith("text/markdown")
    assert md_name.endswith(".md")
    assert "# Experiment Summary:" in md_bytes.decode("utf-8")
