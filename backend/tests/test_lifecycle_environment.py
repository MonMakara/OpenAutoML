"""Tests for execution environment snapshot capture, secret safety & comparison (AML-120)."""

import json
import os
from pathlib import Path

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.lifecycle.environment import (
    EnvironmentSnapshotService,
    collect_runtime_environment,
    compare_environment_payloads,
)


def test_environment_snapshot_captures_real_versions_without_leaking_secrets(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-never-export-this")
    monkeypatch.setenv("DATABASE_PASSWORD", "super-secret-db-pass")

    db_url = f"sqlite:///{tmp_path / 'env.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)

    svc = EnvironmentSnapshotService(db)
    snap = svc.capture_and_persist(
        entity_type="training", entity_id="tr-env-1", random_state=42, cpu_workers=2, blas_threads=1
    )
    serialized = json.dumps(snap)
    assert "sk-never-export-this" not in serialized
    assert "super-secret-db-pass" not in serialized
    assert str(tmp_path) not in serialized
    assert os.path.expanduser("~") not in serialized

    assert snap["packages"]["scikit-learn"] is not None
    assert snap["packages"]["pandas"] is not None
    assert snap["packages"]["numpy"] is not None
    assert len(snap["snapshot_sha256"]) == 64

    # Comparison detects package mismatch & handles missing historical env honestly
    cur = collect_runtime_environment(random_state=42)
    same = compare_environment_payloads(snap, cur)
    assert same["comparable"] is True
    assert same["identical"] is True

    mutated = dict(cur)
    mutated["packages"] = {**cur["packages"], "scikit-learn": "0.0.1"}
    diff = compare_environment_payloads(snap, mutated)
    assert diff["identical"] is False
    assert any(d["field"] == "packages.scikit-learn" for d in diff["differences"])

    missing_hist = compare_environment_payloads(None, cur)
    assert missing_hist["comparable"] is False
