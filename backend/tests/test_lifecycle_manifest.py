"""Tests for deterministic portable reproduction manifests & integrity hashing (AML-120)."""

import json
from pathlib import Path

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.lifecycle.reproduction_manifest import (
    ReproductionManifestBuilder,
    verify_manifest_integrity,
)
from tests.test_lifecycle_model_registry import _seed_training_artifact


def test_reproduction_manifest_deterministic_hash_and_tamper_detection(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'manifest.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    storage = LocalStorageService(settings.storage_dir)
    storage.ensure_directories()
    db = DatabaseManager(database_url=db_url)

    _seed_training_artifact(db, storage, suffix="m1")
    builder = ReproductionManifestBuilder(db)
    m1 = builder.build_for_training_run("tr-m1")
    m2 = builder.build_for_training_run("tr-m1")

    # Deterministic SHA-256 across calls & zero local path leakage
    assert m1["manifest_sha256"] == m2["manifest_sha256"]
    assert str(tmp_path) not in json.dumps(m1)
    assert "storage_key" not in json.dumps(m1)

    ok, _msg = verify_manifest_integrity(m1)
    assert ok is True

    # Tampering invalidates manifest integrity
    tampered = dict(m1)
    tampered["random_state"] = 999
    ok_bad, msg_bad = verify_manifest_integrity(tampered)
    assert ok_bad is False
    assert "mismatch" in msg_bad.lower()
