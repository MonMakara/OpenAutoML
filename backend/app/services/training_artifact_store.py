"""Trusted internal classification pipeline artifact storage with SHA-256 verification.

SECURITY TRUST BOUNDARY:
Internal pipeline artifacts use joblib (pickle-based) serialization, which can execute
arbitrary Python code when deserialized. Artifacts stored here are strictly application-
managed outputs written inside `LocalStorageService("models")`, verified by database
ownership and SHA-256 integrity BEFORE `joblib.load()` is ever called. OpenAutoML never
accepts arbitrary user-uploaded `.pkl` or `.joblib` files.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import io
import platform
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from app.core.storage import StorageError, StorageService
from app.ml_engine.training.common import MAX_ARTIFACT_SIZE_BYTES, TRAINING_SCHEMA_VERSION
from app.ml_engine.training.comparison import RefitResult, RegressionRefitResult
from app.ml_engine.training.exceptions import ArtifactIntegrityError

ARTIFACT_TRUST_BOUNDARY_NOTE = (
    "Internal pipeline artifacts use joblib (pickle-based) serialization and are trusted "
    "application-managed outputs only. They are integrity-verified via SHA-256 before loading; "
    "arbitrary user-uploaded pickle or joblib files are never accepted."
)


@dataclass(frozen=True)
class StoredClassificationArtifact:
    """API-safe handle for a stored classification artifact (never exposes OS paths)."""

    storage_key: str
    sha256_checksum: str
    size_bytes: int
    metadata: dict[str, Any]
    created_at: str


def _collect_dependency_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }


class ClassificationArtifactStore:
    """Manages integrity-checked internal classification pipeline bundles in `storage/models`."""

    STORAGE_CATEGORY = "models"

    def __init__(
        self,
        storage: StorageService,
        *,
        max_artifact_size_bytes: int = MAX_ARTIFACT_SIZE_BYTES,
    ) -> None:
        self._storage = storage
        self._max_bytes = max(1024, int(max_artifact_size_bytes))

    def save_refit_artifact(
        self,
        refit_result: RefitResult | RegressionRefitResult,
        *,
        training_run_id: str,
        candidate_id: str,
        experiment_id: str,
        dataset_id: str,
        dataset_checksum: str,
        split_id: str,
        extra_metadata: dict[str, Any] | None = None,
    ) -> StoredClassificationArtifact:
        """Serialize and atomically store a refitted supervised pipeline bundle."""
        created_at = datetime.now(UTC).isoformat()
        is_reg = isinstance(refit_result, RegressionRefitResult)
        metadata: dict[str, Any] = {
            "artifact_schema_version": TRAINING_SCHEMA_VERSION,
            "task_family": "regression" if is_reg else "classification",
            "training_run_id": training_run_id,
            "candidate_id": candidate_id,
            "experiment_id": experiment_id,
            "dataset_id": dataset_id,
            "dataset_checksum": dataset_checksum,
            "split_id": split_id,
            "model_id": refit_result.model_id,
            "display_name": refit_result.display_name,
            "label": refit_result.label,
            "input_features": list(refit_result.input_features),
            "output_features": list(refit_result.output_features),
            "effective_hyperparameters": dict(refit_result.effective_hyperparameters),
            "applied_adjustments": list(refit_result.applied_adjustments),
            "refit_partitions_used": list(refit_result.refit_partitions_used),
            "refit_row_count": int(refit_result.refit_row_count),
            "held_out_test_row_count": int(refit_result.held_out_test_row_count),
            "fit_duration_seconds": float(refit_result.fit_duration_seconds),
            "dependency_versions": _collect_dependency_versions(),
            "trust_boundary_note": ARTIFACT_TRUST_BOUNDARY_NOTE,
            "created_at": created_at,
        }
        if extra_metadata:
            for k, v in extra_metadata.items():
                if k not in metadata:
                    metadata[k] = v

        if is_reg:
            metadata["target_metadata"] = dict(refit_result.target_metadata)
            metadata["target_transform_method"] = refit_result.target_transform_method
            bundle: dict[str, Any] = {
                "artifact_schema_version": TRAINING_SCHEMA_VERSION,
                "task_family": "regression",
                "metadata": metadata,
                "pipeline": refit_result.fitted_pipeline,
            }
        else:
            metadata["label_mapping"] = dict(refit_result.label_mapping)
            bundle = {
                "artifact_schema_version": TRAINING_SCHEMA_VERSION,
                "task_family": "classification",
                "metadata": metadata,
                "pipeline": refit_result.fitted_pipeline,
                "label_manager": refit_result.label_manager,
            }

        buf = io.BytesIO()
        try:
            joblib.dump(bundle, buf, compress=3)
        except Exception as exc:
            raise ArtifactIntegrityError(f"Failed to serialize pipeline: {exc}") from exc

        size_bytes = buf.tell()
        if size_bytes <= 0:
            raise ArtifactIntegrityError("Serialized classification artifact is empty.")
        if size_bytes > self._max_bytes:
            raise ArtifactIntegrityError(
                f"Serialized artifact size ({size_bytes:,} bytes) exceeds configured limit "
                f"({self._max_bytes:,} bytes)."
            )

        buf.seek(0)
        try:
            stored = self._storage.save_stream(
                self.STORAGE_CATEGORY,
                buf,
                extension=".joblib",
                max_file_size_bytes=self._max_bytes,
            )
        except StorageError as exc:
            raise ArtifactIntegrityError(
                f"Failed to persist artifact in model storage: {exc}"
            ) from exc

        return StoredClassificationArtifact(
            storage_key=stored.storage_key,
            sha256_checksum=stored.sha256_checksum,
            size_bytes=stored.size_bytes,
            metadata=metadata,
            created_at=created_at,
        )

    def load_verified_artifact(
        self,
        *,
        storage_key: str,
        expected_sha256: str,
        expected_dataset_checksum: str | None = None,
    ) -> dict[str, Any]:
        """Verify SHA-256 integrity BEFORE deserializing a trusted internal artifact."""
        try:
            with self._storage.open_file(self.STORAGE_CATEGORY, storage_key) as fh:
                raw = fh.read(self._max_bytes + 1)
        except StorageError as exc:
            raise ArtifactIntegrityError(
                "Persisted classification artifact is unavailable in model storage."
            ) from exc

        if len(raw) > self._max_bytes:
            raise ArtifactIntegrityError("Stored artifact exceeds maximum permitted size.")

        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha256:
            raise ArtifactIntegrityError(
                "Artifact SHA-256 integrity check failed; refused to deserialize tampered artifact."
            )

        try:
            bundle = joblib.load(io.BytesIO(raw))
        except Exception as exc:
            raise ArtifactIntegrityError(f"Failed to deserialize verified artifact: {exc}") from exc

        if not isinstance(bundle, dict) or "pipeline" not in bundle or "metadata" not in bundle:
            raise ArtifactIntegrityError("Deserialized artifact bundle has an invalid structure.")

        if (
            expected_dataset_checksum
            and bundle["metadata"].get("dataset_checksum") != expected_dataset_checksum
        ):
            raise ArtifactIntegrityError(
                "Artifact dataset checksum does not match the expected dataset."
            )
        return bundle

    def delete_artifact(self, storage_key: str) -> bool:
        return self._storage.delete_file(self.STORAGE_CATEGORY, storage_key)


# Task-neutral aliases for shared classification + regression usage.
StoredTrainingArtifact = StoredClassificationArtifact
TrainingArtifactStore = ClassificationArtifactStore
