"""Immutable configuration version tracking & structured diffing across ML stages (Step 6 / AML-120)."""

import hashlib
import json
from typing import Any

from sqlalchemy import select

from app.core.database import DatabaseManager
from app.lifecycle.exceptions import LifecycleError, LifecycleNotFoundError
from app.models.experiment import ExperimentSnapshot
from app.models.lifecycle import ConfigurationVersion
from app.repositories.lifecycle_repository import SQLAlchemyLifecycleRepository

VALID_CONFIG_TYPES: frozenset[str] = frozenset(
    {"preprocessing", "experiment", "training", "optimization", "evaluation", "explainability"}
)


def compute_config_checksum(snapshot: dict[str, Any]) -> str:
    """Deterministic SHA-256 digest of a canonical JSON configuration payload."""
    canonical = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _classify_diff_category(path: str) -> str:
    low = path.lower()
    if "target" in low:
        return "target_column"
    if "feature" in low:
        return "selected_features"
    if "preprocess" in low or "steps" in low:
        return "preprocessing"
    if "random_state" in low or "seed" in low:
        return "random_state"
    if "cross_validation" in low or "cv" in low or "n_splits" in low:
        return "cross_validation"
    if "split" in low:
        return "split_strategy"
    if "hyperparameter" in low or "candidates" in low:
        return "model_hyperparameters"
    if "metric" in low:
        return "evaluation_metrics"
    if "resource" in low or "timeout" in low or "max_trials" in low:
        return "resource_limits"
    if "search_space" in low:
        return "optimization_search_spaces"
    return "general"


def diff_configurations(
    base: dict[str, Any],
    target: dict[str, Any],
    *,
    prefix: str = "",
    max_depth: int = 6,
) -> list[dict[str, Any]]:
    """Compute a deterministic, structured diff between two JSON configuration dicts."""
    changes: list[dict[str, Any]] = []
    all_keys = sorted(set(base.keys()) | set(target.keys()))
    for key in all_keys:
        path = f"{prefix}.{key}" if prefix else str(key)
        in_base = key in base
        in_target = key in target
        if not in_base:
            changes.append(
                {
                    "path": path,
                    "change_type": "added",
                    "category": _classify_diff_category(path),
                    "old_value": None,
                    "new_value": target[key],
                }
            )
        elif not in_target:
            changes.append(
                {
                    "path": path,
                    "change_type": "removed",
                    "category": _classify_diff_category(path),
                    "old_value": base[key],
                    "new_value": None,
                }
            )
        else:
            b_val = base[key]
            t_val = target[key]
            if b_val == t_val:
                continue
            if isinstance(b_val, dict) and isinstance(t_val, dict) and max_depth > 0:
                changes.extend(
                    diff_configurations(b_val, t_val, prefix=path, max_depth=max_depth - 1)
                )
            else:
                changes.append(
                    {
                        "path": path,
                        "change_type": "changed",
                        "category": _classify_diff_category(path),
                        "old_value": b_val,
                        "new_value": t_val,
                    }
                )
    return changes


class ConfigurationVersionService:
    """Persists immutable configuration versions and diffs them alongside M5 ExperimentSnapshots."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    @staticmethod
    def _to_dict(ver: ConfigurationVersion) -> dict[str, Any]:
        return {
            "id": ver.id,
            "source": "configuration_version",
            "config_type": ver.config_type,
            "entity_id": ver.entity_id,
            "experiment_id": ver.experiment_id,
            "dataset_id": ver.dataset_id,
            "dataset_version_id": ver.dataset_version_id,
            "version_number": ver.version_number,
            "parent_version_id": ver.parent_version_id,
            "config_checksum": ver.config_checksum,
            "description": ver.description,
            "snapshot": json.loads(ver.snapshot_json) if ver.snapshot_json else {},
            "created_at": ver.created_at.isoformat(),
        }

    def record_version(
        self,
        *,
        config_type: str,
        entity_id: str,
        snapshot: dict[str, Any],
        experiment_id: str | None = None,
        dataset_id: str | None = None,
        dataset_version_id: str | None = None,
        parent_version_id: str | None = None,
        description: str = "",
    ) -> dict[str, Any]:
        if config_type not in VALID_CONFIG_TYPES:
            raise LifecycleError(f"Unsupported configuration type '{config_type}'.")
        checksum = compute_config_checksum(snapshot)
        payload_json = json.dumps(snapshot, sort_keys=True, allow_nan=False)
        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            ver_num = repo.next_config_version_number(config_type, entity_id)
            ver = repo.create_config_version(
                ConfigurationVersion(
                    config_type=config_type,
                    entity_id=entity_id,
                    experiment_id=experiment_id,
                    dataset_id=dataset_id,
                    dataset_version_id=dataset_version_id,
                    version_number=ver_num,
                    parent_version_id=parent_version_id,
                    config_checksum=checksum,
                    description=description.strip()[:500],
                    snapshot_json=payload_json,
                )
            )
            if experiment_id:
                repo.add_activity_event(
                    experiment_id=experiment_id,
                    event_type="configuration_saved",
                    actor_type="user",
                    related_entity_type="configuration_version",
                    related_entity_id=ver.id,
                    summary=f"Recorded {config_type} configuration version v{ver_num}.",
                )
            return self._to_dict(ver)

    def list_experiment_versions(self, experiment_id: str) -> list[dict[str, Any]]:
        """List immutable ConfigurationVersions and M5 ExperimentSnapshots for an experiment."""
        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            items = [
                self._to_dict(v) for v in repo.list_config_versions(experiment_id=experiment_id)
            ]
            snaps = list(
                session.scalars(
                    select(ExperimentSnapshot)
                    .where(ExperimentSnapshot.experiment_id == experiment_id)
                    .order_by(ExperimentSnapshot.created_at.desc())
                ).all()
            )
            for s in snaps:
                items.append(
                    {
                        "id": s.id,
                        "source": "experiment_snapshot",
                        "config_type": "experiment",
                        "entity_id": s.experiment_id,
                        "experiment_id": s.experiment_id,
                        "dataset_id": s.dataset_id,
                        "dataset_version_id": None,
                        "version_number": s.experiment_version,
                        "parent_version_id": None,
                        "config_checksum": s.snapshot_sha256,
                        "description": f"Frozen experiment snapshot (v{s.experiment_version})",
                        "snapshot": json.loads(s.snapshot_json) if s.snapshot_json else {},
                        "created_at": s.created_at.isoformat(),
                    }
                )
            items.sort(key=lambda x: x["created_at"], reverse=True)
            return items

    def _load_snapshot_by_id(
        self, session: Any, version_id: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cv = session.get(ConfigurationVersion, version_id)
        if cv is not None:
            meta = {
                "id": cv.id,
                "source": "configuration_version",
                "config_type": cv.config_type,
                "version_number": cv.version_number,
                "config_checksum": cv.config_checksum,
            }
            return meta, json.loads(cv.snapshot_json)
        snap = session.get(ExperimentSnapshot, version_id)
        if snap is not None:
            meta = {
                "id": snap.id,
                "source": "experiment_snapshot",
                "config_type": "experiment",
                "version_number": snap.experiment_version,
                "config_checksum": snap.snapshot_sha256,
            }
            return meta, json.loads(snap.snapshot_json)
        raise LifecycleNotFoundError(f"Configuration version or snapshot '{version_id}' not found.")

    def compare_versions(self, base_version_id: str, target_version_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            base_meta, base_cfg = self._load_snapshot_by_id(session, base_version_id)
            target_meta, target_cfg = self._load_snapshot_by_id(session, target_version_id)
        changes = diff_configurations(base_cfg, target_cfg)
        categories = sorted({c["category"] for c in changes})
        return {
            "base": base_meta,
            "target": target_meta,
            "identical": base_meta["config_checksum"] == target_meta["config_checksum"],
            "change_count": len(changes),
            "changed_categories": categories,
            "changes": changes,
        }
