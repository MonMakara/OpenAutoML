"""Reproducible dataset split manifest serialization and storage via LocalStorageService."""

from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import io
import json
from typing import Any
from uuid import uuid4

from app.core.storage import StorageError, StorageService
from app.ml_engine.experiments.common import (
    EXPERIMENT_SCHEMA_VERSION,
    ExperimentCompatibilityError,
)
from app.ml_engine.experiments.data_splitter import SplitResult


@dataclass(frozen=True)
class StoredSplitManifest:
    """API-safe handle for a persisted split manifest (never exposes OS filesystem paths)."""

    split_id: str
    dataset_id: str
    dataset_checksum: str
    experiment_version: int
    storage_key: str
    manifest_sha256: str
    mode: str
    strategy: str
    random_state: int | None
    train_count: int
    validation_count: int
    test_count: int
    excluded_count: int
    created_at: str


class SplitManifestStore:
    """Stores compact JSON row-index split manifests behind `LocalStorageService('reports')`.

    Avoids duplicating complete CSV/XLSX datasets or storing huge row-ID blobs in SQLite,
    and verifies both `dataset_checksum` and `manifest_sha256` before reuse.
    """

    STORAGE_CATEGORY = "reports"

    def __init__(self, storage: StorageService) -> None:
        self._storage = storage

    def save(
        self,
        *,
        dataset_id: str,
        dataset_checksum: str,
        experiment_version: int,
        split_result: SplitResult,
        split_id: str | None = None,
    ) -> StoredSplitManifest:
        sid = split_id or str(uuid4())
        created_at = datetime.now(UTC).isoformat()
        payload = {
            "manifest_schema_version": EXPERIMENT_SCHEMA_VERSION,
            "split_id": sid,
            "dataset_id": dataset_id,
            "dataset_checksum": dataset_checksum,
            "experiment_version": experiment_version,
            "created_at": created_at,
            **split_result.to_manifest_dict(),
        }
        raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        stored = self._storage.save_stream(
            self.STORAGE_CATEGORY,
            io.BytesIO(raw),
            extension=".json",
        )
        return StoredSplitManifest(
            split_id=sid,
            dataset_id=dataset_id,
            dataset_checksum=dataset_checksum,
            experiment_version=experiment_version,
            storage_key=stored.storage_key,
            manifest_sha256=stored.sha256_checksum,
            mode=split_result.mode,
            strategy=split_result.strategy,
            random_state=split_result.random_state,
            train_count=len(split_result.train_indices),
            validation_count=len(split_result.validation_indices),
            test_count=len(split_result.test_indices),
            excluded_count=len(split_result.excluded_rows),
            created_at=created_at,
        )

    def load_verified(
        self,
        *,
        storage_key: str,
        expected_dataset_checksum: str,
        expected_manifest_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Load a split manifest and verify dataset & manifest integrity before reuse."""
        try:
            with self._storage.open_file(self.STORAGE_CATEGORY, storage_key) as fh:
                raw = fh.read()
        except StorageError as exc:
            raise ExperimentCompatibilityError(
                "Persisted split manifest is unavailable in storage."
            ) from exc

        actual_sha = hashlib.sha256(raw).hexdigest()
        if expected_manifest_sha256 and actual_sha != expected_manifest_sha256:
            raise ExperimentCompatibilityError(
                "Split manifest checksum verification failed; regenerate split before training."
            )

        try:
            manifest = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ExperimentCompatibilityError(
                "Persisted split manifest is corrupted and cannot be parsed."
            ) from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get("dataset_checksum") != expected_dataset_checksum
        ):
            raise ExperimentCompatibilityError(
                "Split manifest was generated for a different dataset checksum and cannot be reused."
            )
        return manifest

    def delete(self, storage_key: str) -> bool:
        """Safely delete a stored split manifest file if present."""
        return self._storage.delete_file(self.STORAGE_CATEGORY, storage_key)
