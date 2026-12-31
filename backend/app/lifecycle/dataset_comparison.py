"""Read-only dataset version schema & summary comparison (Step 5 / AML-120)."""

import json
from typing import Any

from app.core.database import DatabaseManager
from app.lifecycle.exceptions import DatasetVersionError, LifecycleNotFoundError
from app.models.lifecycle import DatasetVersion
from app.repositories.lifecycle_repository import SQLAlchemyLifecycleRepository

MAX_COMPARE_COLUMNS = 500


def compare_dataset_version_payloads(
    base_ver: DatasetVersion,
    target_ver: DatasetVersion,
) -> dict[str, Any]:
    """Compare two immutable DatasetVersion metadata & schema payloads without mutating files."""
    if base_ver.dataset_id != target_ver.dataset_id:
        raise DatasetVersionError("Cannot compare versions belonging to different datasets.")

    base_schema = json.loads(base_ver.schema_json) if base_ver.schema_json else {}
    target_schema = json.loads(target_ver.schema_json) if target_ver.schema_json else {}

    base_cols = {str(c["name"]): c for c in base_schema.get("columns", [])[:MAX_COMPARE_COLUMNS]}
    target_cols = {
        str(c["name"]): c for c in target_schema.get("columns", [])[:MAX_COMPARE_COLUMNS]
    }

    added_columns = sorted(set(target_cols) - set(base_cols))
    removed_columns = sorted(set(base_cols) - set(target_cols))
    shared_columns = sorted(set(base_cols) & set(target_cols))

    type_changes: list[dict[str, Any]] = []
    missing_changes: list[dict[str, Any]] = []
    for col in shared_columns:
        b = base_cols[col]
        t = target_cols[col]
        b_type = str(b.get("inferred_type", "unknown"))
        t_type = str(t.get("inferred_type", "unknown"))
        if b_type != t_type:
            type_changes.append({"column": col, "from_type": b_type, "to_type": t_type})
        b_miss = int(b.get("missing_count", 0))
        t_miss = int(t.get("missing_count", 0))
        if b_miss != t_miss:
            missing_changes.append(
                {
                    "column": col,
                    "base_missing": b_miss,
                    "target_missing": t_miss,
                    "delta": t_miss - b_miss,
                }
            )

    base_num = base_schema.get("numerical_summary", {}) or {}
    target_num = target_schema.get("numerical_summary", {}) or {}
    numerical_changes: list[dict[str, Any]] = []
    for col in sorted(set(base_num) & set(target_num)):
        bn = base_num[col] or {}
        tn = target_num[col] or {}
        entry: dict[str, Any] = {"column": col, "metrics": {}}
        for metric in ("mean", "median", "min", "max", "std"):
            bv = bn.get(metric)
            tv = tn.get(metric)
            if isinstance(bv, (int, float)) and isinstance(tv, (int, float)):
                entry["metrics"][metric] = {
                    "base": round(float(bv), 6),
                    "target": round(float(tv), 6),
                    "delta": round(float(tv - bv), 6),
                }
        if entry["metrics"]:
            numerical_changes.append(entry)

    identical = base_ver.sha256_checksum == target_ver.sha256_checksum
    incompatible_reasons: list[str] = []
    if removed_columns:
        incompatible_reasons.append(
            f"{len(removed_columns)} column(s) removed ({', '.join(removed_columns[:5])})."
        )
    if type_changes:
        incompatible_reasons.append(
            f"{len(type_changes)} column(s) changed inferred type "
            f"({', '.join(tc['column'] for tc in type_changes[:5])})."
        )

    if identical:
        compatibility = "identical_content"
        impact = "Identical file checksums; existing experiments and split manifests remain fully compatible."
    elif incompatible_reasons:
        compatibility = "potentially_incompatible"
        impact = (
            "Existing experiments referencing removed or re-typed columns may fail validation "
            "or require updated preprocessing/feature selection."
        )
    else:
        compatibility = "compatible_schema"
        impact = (
            "All prior columns retain compatible inferred types. Historical split manifests are "
            "tied to the original dataset checksum and should be regenerated if rows changed."
        )

    base_rows = int(base_ver.row_count or 0)
    target_rows = int(target_ver.row_count or 0)
    base_dups = int(base_schema.get("duplicate_row_count", 0))
    target_dups = int(target_schema.get("duplicate_row_count", 0))

    return {
        "dataset_id": base_ver.dataset_id,
        "base_version": {
            "id": base_ver.id,
            "version_number": base_ver.version_number,
            "sha256_checksum": base_ver.sha256_checksum,
            "row_count": base_rows,
            "column_count": int(base_ver.column_count or 0),
            "file_size_bytes": base_ver.file_size_bytes,
            "duplicate_row_count": base_dups,
        },
        "target_version": {
            "id": target_ver.id,
            "version_number": target_ver.version_number,
            "sha256_checksum": target_ver.sha256_checksum,
            "row_count": target_rows,
            "column_count": int(target_ver.column_count or 0),
            "file_size_bytes": target_ver.file_size_bytes,
            "duplicate_row_count": target_dups,
        },
        "deltas": {
            "row_count_delta": target_rows - base_rows,
            "column_count_delta": int(target_ver.column_count or 0)
            - int(base_ver.column_count or 0),
            "file_size_bytes_delta": target_ver.file_size_bytes - base_ver.file_size_bytes,
            "duplicate_row_count_delta": target_dups - base_dups,
        },
        "schema_changes": {
            "added_columns": added_columns,
            "removed_columns": removed_columns,
            "type_changes": type_changes,
        },
        "missing_value_changes": missing_changes,
        "numerical_summary_changes": numerical_changes,
        "compatibility": compatibility,
        "incompatible_reasons": incompatible_reasons,
        "experiment_compatibility_impact": impact,
        "methodology_disclosure": (
            "Comparison evaluates stored schema and summary metadata only; row-level diffs are "
            "not claimed because tabular datasets do not guarantee a stable row identity key."
        ),
    }


class DatasetVersionComparisonService:
    """Service wrapper comparing two persisted DatasetVersion records."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    def compare_versions(
        self, dataset_id: str, base_version_id: str, target_version_id: str
    ) -> dict[str, Any]:
        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            base_ver = repo.get_dataset_version(base_version_id)
            target_ver = repo.get_dataset_version(target_version_id)
            if base_ver is None or base_ver.dataset_id != dataset_id:
                raise LifecycleNotFoundError(f"Base dataset version '{base_version_id}' not found.")
            if target_ver is None or target_ver.dataset_id != dataset_id:
                raise LifecycleNotFoundError(
                    f"Target dataset version '{target_version_id}' not found."
                )
            return compare_dataset_version_payloads(base_ver, target_ver)
