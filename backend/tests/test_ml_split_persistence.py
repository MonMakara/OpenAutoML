"""Tests for reproducible split manifest storage, checksum verification, and deletion."""

from pathlib import Path

import pandas as pd
import pytest

from app.core.storage import LocalStorageService
from app.ml_engine.experiments.common import ExperimentCompatibilityError
from app.ml_engine.experiments.config import SplitConfig
from app.ml_engine.experiments.data_splitter import generate_dataset_split
from app.ml_engine.experiments.preparation_boundaries import prepare_eligible_dataset
from app.services.split_manifest_store import SplitManifestStore


def test_split_manifest_save_load_checksum_guard_and_delete(tmp_path: Path) -> None:
    storage = LocalStorageService(tmp_path / "storage")
    store = SplitManifestStore(storage)

    df = pd.DataFrame({"x": list(range(30)), "y": [0, 1] * 15})
    view = prepare_eligible_dataset(
        df, target_column="y", problem_type="binary_classification", selected_features=["x"]
    )
    split = generate_dataset_split(
        view,
        SplitConfig(mode="train_test", strategy="stratified", train_size=0.8, test_size=0.2),
        problem_type="binary_classification",
    )

    saved = store.save(
        dataset_id="ds-1",
        dataset_checksum="a" * 64,
        experiment_version=1,
        split_result=split,
    )
    assert saved.train_count == 24
    assert saved.test_count == 6

    loaded = store.load_verified(
        storage_key=saved.storage_key,
        expected_dataset_checksum="a" * 64,
        expected_manifest_sha256=saved.manifest_sha256,
    )
    assert loaded["train_indices"] == split.train_indices
    assert loaded["test_indices"] == split.test_indices

    # Mismatched dataset checksum must be refused (never silent reuse!).
    with pytest.raises(ExperimentCompatibilityError):
        store.load_verified(
            storage_key=saved.storage_key,
            expected_dataset_checksum="b" * 64,
        )

    # Deleting manifest removes file cleanly.
    assert store.delete(saved.storage_key) is True
    assert storage.exists("reports", saved.storage_key) is False
