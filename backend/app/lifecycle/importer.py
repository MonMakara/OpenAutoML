"""Safe, untrusted JSON experiment configuration & manifest import (Step 20 / AML-120)."""

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.core.database import DatabaseManager
from app.lifecycle.exceptions import ImportValidationError, LifecycleNotFoundError
from app.lifecycle.reproduction_manifest import MANIFEST_SCHEMA_VERSION, verify_manifest_integrity
from app.ml_engine.experiments.config import ExperimentConfig
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
import app.ml_engine.training.regression.models  # noqa: F401
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.repositories.lifecycle_repository import SQLAlchemyLifecycleRepository

MAX_IMPORT_BYTES = 512 * 1024  # 512 KiB
MAX_JSON_DEPTH = 10
FORBIDDEN_IMPORT_EXTENSIONS: frozenset[str] = frozenset(
    {".pkl", ".pickle", ".joblib", ".py", ".sh"}
)
FORBIDDEN_IMPORT_KEYS: frozenset[str] = frozenset(
    {
        "__reduce__",
        "__reduce_ex__",
        "__class__",
        "__globals__",
        "python_code",
        "code",
        "eval",
        "exec",
        "storage_key",
        "manifest_storage_key",
        "diagnostics_storage_key",
        "results_storage_key",
        "joblib_path",
        "pickle_bytes",
    }
)


def _reject_non_finite(token: str) -> Any:
    raise ImportValidationError(f"Non-finite JSON constant '{token}' is prohibited in imports.")


def _scan_untrusted_payload(obj: Any, *, depth: int = 0) -> None:
    if depth > MAX_JSON_DEPTH:
        raise ImportValidationError(
            f"Imported JSON exceeds maximum nesting depth ({MAX_JSON_DEPTH})."
        )
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k)
            if key_str in FORBIDDEN_IMPORT_KEYS:
                raise ImportValidationError(
                    f"Prohibited key '{key_str}' detected in imported payload."
                )
            _scan_untrusted_payload(v, depth=depth + 1)
    elif isinstance(obj, list):
        if len(obj) > 500:
            raise ImportValidationError("Imported JSON array exceeds safety bound of 500 items.")
        for item in obj:
            _scan_untrusted_payload(item, depth=depth + 1)


def _parse_untrusted_json(raw_bytes: bytes, *, filename: str | None = None) -> dict[str, Any]:
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in FORBIDDEN_IMPORT_EXTENSIONS:
            raise ImportValidationError(
                f"File extension '{ext}' is strictly prohibited for experiment import. Upload JSON only."
            )
    if not raw_bytes:
        raise ImportValidationError("Imported file is empty.")
    if len(raw_bytes) > MAX_IMPORT_BYTES:
        raise ImportValidationError(
            f"Imported payload exceeds maximum allowed size ({MAX_IMPORT_BYTES} bytes)."
        )
    if b"\x00" in raw_bytes:
        raise ImportValidationError("Binary NUL bytes detected; only UTF-8 JSON is permitted.")
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_non_finite)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ImportValidationError(f"Invalid UTF-8 JSON payload: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ImportValidationError("Imported JSON root must be an object.")
    _scan_untrusted_payload(parsed)
    return parsed


class ExperimentImportService:
    """Validates untrusted imported configs/manifests and requires user review before creation."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    def validate_and_preview_import(
        self,
        raw_bytes: bytes,
        *,
        target_dataset_id: str | None = None,
        filename: str | None = None,
    ) -> dict[str, Any]:
        payload = _parse_untrusted_json(raw_bytes, filename=filename)

        warnings: list[str] = []
        errors: list[str] = []
        import_kind = "unknown"
        expected_dataset_checksum: str | None = None
        algos_to_check: list[str] = []
        candidate_exp_cfg: dict[str, Any] = {}

        if "manifest_schema_version" in payload:
            import_kind = "reproduction_manifest"
            ok, msg = verify_manifest_integrity(payload)
            if not ok:
                errors.append(msg)
            expected_dataset_checksum = payload.get("dataset_checksum")
            if payload.get("model_algorithm"):
                algos_to_check.append(str(payload["model_algorithm"]))
            candidate_exp_cfg = {
                "name": str(payload.get("experiment_name") or "Imported Experiment")[:120],
                "target_column": payload.get("target_column"),
                "problem_type": payload.get("problem_type"),
                "selected_features": payload.get("selected_features") or [],
            }
            if payload.get("split_config"):
                candidate_exp_cfg["split"] = payload["split_config"]
            if payload.get("cross_validation"):
                candidate_exp_cfg["cross_validation"] = payload["cross_validation"]
            if payload.get("metrics_config"):
                candidate_exp_cfg["metrics"] = payload["metrics_config"]
            if payload.get("imbalance_config"):
                candidate_exp_cfg["imbalance"] = payload["imbalance_config"]

        elif "export_schema_version" in payload and isinstance(payload.get("experiment"), dict):
            import_kind = "json_config"
            if payload.get("export_schema_version") != "1.0":
                errors.append(
                    f"Unsupported export_schema_version '{payload.get('export_schema_version')}'."
                )
            exp_block = payload["experiment"]
            expected_dataset_checksum = exp_block.get("dataset_checksum")
            raw_cfg = exp_block.get("config") if isinstance(exp_block.get("config"), dict) else {}
            candidate_exp_cfg = dict(raw_cfg)
            candidate_exp_cfg.setdefault("name", exp_block.get("name") or "Imported Experiment")
            candidate_exp_cfg.setdefault("target_column", exp_block.get("target_column"))
            candidate_exp_cfg.setdefault("problem_type", exp_block.get("problem_type"))
        else:
            raise ImportValidationError(
                "Unrecognized import format: expected OpenAutoML export bundle (export_schema_version) "
                "or reproduction manifest (manifest_schema_version)."
            )

        # Validate experiment configuration strictly via ExperimentConfig
        validated_cfg: dict[str, Any] | None = None
        try:
            parsed_cfg = ExperimentConfig.model_validate(candidate_exp_cfg)
            validated_cfg = parsed_cfg.model_dump(mode="json")
        except ValidationError as exc:
            errors.append(f"Experiment configuration validation failed: {exc}")

        # Check algorithm availability (never auto-install)
        missing_algos = []
        for mid in sorted(set(algos_to_check)):
            spec = DEFAULT_MODEL_REGISTRY.get(mid)
            if spec is None or not spec.is_available:
                missing_algos.append(mid)
        if missing_algos:
            warnings.append(
                f"Algorithm(s) not currently available locally: {', '.join(missing_algos)}."
            )

        # Check local target dataset compatibility when specified
        dataset_compatibility: dict[str, Any] = {"checked": False}
        if target_dataset_id:
            with self._db.session_scope() as session:
                ds = session.get(Dataset, target_dataset_id)
                if ds is None:
                    errors.append(f"Target dataset '{target_dataset_id}' not found.")
                else:
                    checksum_match = (
                        expected_dataset_checksum is not None
                        and ds.sha256_checksum == expected_dataset_checksum
                    )
                    if expected_dataset_checksum and not checksum_match:
                        warnings.append(
                            "Target dataset SHA-256 differs from the exported reference dataset checksum."
                        )
                    dataset_compatibility = {
                        "checked": True,
                        "dataset_id": ds.id,
                        "display_name": ds.display_name,
                        "checksum_matches_reference": checksum_match,
                    }

        return {
            "valid": len(errors) == 0,
            "review_required": True,
            "import_kind": import_kind,
            "supported_schema_versions": [MANIFEST_SCHEMA_VERSION],
            "errors": errors,
            "warnings": warnings,
            "missing_algorithms": missing_algos,
            "dataset_compatibility": dataset_compatibility,
            "preview_config": validated_cfg,
            "security_and_governance_notice": (
                "Imported configurations are parsed strictly as declarative JSON (no code "
                "execution, no pickle/joblib loading, no automatic package installation) and "
                "NEVER inherit prior held-out test evaluation privileges or fabricated metrics."
            ),
        }

    def create_experiment_from_import(
        self,
        raw_bytes: bytes,
        *,
        target_dataset_id: str,
        confirmed_review: bool,
        name_override: str | None = None,
        filename: str | None = None,
    ) -> dict[str, Any]:
        if not confirmed_review:
            raise ImportValidationError(
                "User review confirmation (confirmed_review=True) is required before creating a "
                "local experiment from an imported configuration."
            )
        preview = self.validate_and_preview_import(
            raw_bytes, target_dataset_id=target_dataset_id, filename=filename
        )
        if not preview["valid"] or not preview["preview_config"]:
            raise ImportValidationError(
                "Cannot import invalid configuration: " + "; ".join(preview["errors"])
            )

        cfg = dict(preview["preview_config"])
        if name_override and name_override.strip():
            cfg["name"] = " ".join(name_override.strip().split())[:120]

        with self._db.session_scope() as session:
            ds = session.get(Dataset, target_dataset_id)
            if ds is None:
                raise LifecycleNotFoundError(f"Dataset '{target_dataset_id}' not found.")
            exp = Experiment(
                dataset_id=ds.id,
                dataset_checksum=ds.sha256_checksum,
                name=cfg["name"],
                description=f"Imported from {preview['import_kind']}.",
                target_column=cfg["target_column"],
                problem_type=cfg["problem_type"],
                status="draft",
                schema_version="1.0",
                version=1,
                config_json=json.dumps(cfg, allow_nan=False),
            )
            session.add(exp)
            session.flush()
            SQLAlchemyLifecycleRepository(session).add_activity_event(
                experiment_id=exp.id,
                event_type="experiment_imported",
                actor_type="user",
                related_entity_type="experiment",
                related_entity_id=exp.id,
                summary=f"Created local draft experiment '{exp.name}' from reviewed {preview['import_kind']}.",
            )
            return {
                "experiment_id": exp.id,
                "name": exp.name,
                "status": exp.status,
                "dataset_id": exp.dataset_id,
                "import_kind": preview["import_kind"],
                "warnings": preview["warnings"],
            }
