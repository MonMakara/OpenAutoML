"""Tests for safe untrusted experiment/manifest import & review gate (AML-120)."""

import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.lifecycle.exceptions import ImportValidationError
from app.lifecycle.exporter import ExperimentExportService
from app.lifecycle.importer import ExperimentImportService
from app.models.experiment import Experiment
from tests.test_lifecycle_model_registry import _seed_training_artifact


def test_validated_import_rejects_malicious_payloads_and_creates_reviewed_draft(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'exp_import.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    storage = LocalStorageService(settings.storage_dir)
    storage.ensure_directories()
    db = DatabaseManager(database_url=db_url)

    _seed_training_artifact(db, storage, suffix="im1")
    with db.session_scope() as session:
        exp = session.get(Experiment, "exp-im1")
        assert exp is not None
        exp.config_json = json.dumps(
            {
                "name": "Original Exported Exp",
                "target_column": "y",
                "problem_type": "binary_classification",
                "selected_features": ["x1", "x2"],
                "metrics": {"primary_metric": "f1"},
            }
        )

    export_bytes, _, _ = ExperimentExportService(db).export_experiment(
        "exp-im1", export_format="json_config"
    )
    imp_svc = ExperimentImportService(db)

    # Rejects .pkl / .joblib, NUL bytes, non-finite NaN, and forbidden keys
    with pytest.raises(ImportValidationError, match="prohibited"):
        imp_svc.validate_and_preview_import(b"{}", filename="model.joblib")
    with pytest.raises(ImportValidationError, match="NUL"):
        imp_svc.validate_and_preview_import(b'{"a": "\x00"}')
    with pytest.raises(ImportValidationError, match="Non-finite"):
        imp_svc.validate_and_preview_import(b'{"x": NaN}')
    with pytest.raises(ImportValidationError, match="Prohibited key"):
        imp_svc.validate_and_preview_import(b'{"export_schema_version": "1.0", "storage_key": "x"}')

    # Preview valid export
    preview = imp_svc.validate_and_preview_import(export_bytes, target_dataset_id="ds-im1")
    assert preview["valid"] is True
    assert preview["review_required"] is True
    assert preview["dataset_compatibility"]["checksum_matches_reference"] is True

    # Must require confirmed_review=True
    with pytest.raises(ImportValidationError, match="review confirmation"):
        imp_svc.create_experiment_from_import(
            export_bytes, target_dataset_id="ds-im1", confirmed_review=False
        )

    # Confirmed import creates fresh draft experiment
    created = imp_svc.create_experiment_from_import(
        export_bytes,
        target_dataset_id="ds-im1",
        confirmed_review=True,
        name_override="Reviewed Local Clone",
    )
    assert created["status"] == "draft"
    assert created["name"] == "Reviewed Local Clone"
    assert created["experiment_id"] != "exp-im1"
