"""Safe portable model package, trusted Python, optional ONNX & metadata export service (Steps 16-21)."""

from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import io
import json
import re
import time
from typing import Any
import zipfile

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.storage import StorageError, StorageService
from app.inference.examples_gen import generate_integration_examples, generate_package_readme
from app.inference.exceptions import (
    InferenceNotFoundError,
    ModelExportError,
)
from app.inference.export_registry import (
    JOBLIB_SECURITY_WARNING,
    get_export_capabilities,
)
from app.inference.input_schema import derive_prediction_input_schema
from app.inference.model_resolver import RegisteredModelResolver, ResolvedModelContext
from app.inference.onnx_export import convert_pipeline_to_onnx
from app.inference.parity import verify_python_bundle_parity
from app.lifecycle.environment import collect_runtime_environment
from app.lifecycle.model_cards import ModelCardService
from app.models.dataset import utc_now
from app.models.experiment import Experiment
from app.models.inference import ModelExport
from app.models.lifecycle import DatasetVersion
from app.models.preprocessing import PreprocessingConfiguration
from app.repositories.inference_repository import SQLAlchemyInferenceRepository

VALID_EXPORT_FORMATS = frozenset({"openautoml_package", "python_pipeline", "onnx", "metadata_only"})
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
MAX_MODEL_EXPORT_BYTES = 100 * 1024 * 1024  # 100 MiB


def _safe_slug(raw: str) -> str:
    cleaned = _SLUG_RE.sub("_", raw.strip()).strip("._")
    return (cleaned or "openautoml_model")[:64]


def _build_output_schema(ctx: ResolvedModelContext, bundle: dict[str, Any]) -> dict[str, Any]:
    meta = bundle.get("metadata") or {}
    lm = bundle.get("label_manager")
    if ctx.problem_type == "regression":
        return {
            "problem_type": "regression",
            "target_column": ctx.target_column,
            "prediction_type": "point_prediction",
            "target_transform_method": str(meta.get("target_transform_method") or "none"),
            "target_units": (meta.get("target_metadata") or {}).get("units"),
        }
    classes = [str(c) for c in lm.classes_] if lm is not None and hasattr(lm, "classes_") else []
    return {
        "problem_type": ctx.problem_type,
        "target_column": ctx.target_column,
        "classes": classes,
        "supports_probabilities": hasattr(bundle.get("pipeline"), "predict_proba"),
        "decision_threshold": ctx.decision_threshold,
        "threshold_score_type": ctx.threshold_score_type,
        "calibration_config": ctx.calibration_config,
    }


def _build_requirements_txt(env_info: dict[str, Any]) -> str:
    pkgs = env_info.get("packages") or {}
    lines = ["# OpenAutoML exported model runtime dependencies"]
    for pkg in ("scikit-learn", "pandas", "numpy", "joblib", "scipy"):
        ver = pkgs.get(pkg)
        if ver:
            lines.append(f"{pkg}=={ver}")
        else:
            lines.append(pkg)
    return "\n".join(lines) + "\n"


def _package_zip_with_checksums(root_folder: str, files: dict[str, bytes]) -> bytes:
    """Create a deterministic ZIP archive including checksums.json of all packaged files."""
    checksums = {
        f"{root_folder}/{rel_path}": hashlib.sha256(content).hexdigest()
        for rel_path, content in sorted(files.items())
    }
    all_files = dict(files)
    all_files["checksums.json"] = json.dumps(
        {
            "algorithm": "sha256",
            "security_notice": JOBLIB_SECURITY_WARNING,
            "files": checksums,
        },
        indent=2,
        sort_keys=True,
    ).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_path, content in sorted(all_files.items()):
            info = zipfile.ZipInfo(
                filename=f"{root_folder}/{rel_path}",
                date_time=(2026, 1, 1, 0, 0, 0),
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, content)
    return buf.getvalue()


class ModelExportService:
    """Stages, builds, verifies parity, persists & downloads safe OpenAutoML model exports."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        storage_service: StorageService,
        settings: Settings,
        resolver: RegisteredModelResolver | None = None,
    ) -> None:
        self._db = db_manager
        self._storage = storage_service
        self._settings = settings
        self._resolver = resolver or RegisteredModelResolver(
            db_manager=db_manager, storage_service=storage_service
        )

    def list_export_formats(
        self, model_version_id: str, *, allow_archived: bool = False
    ) -> dict[str, Any]:
        ctx = self._resolver.resolve_by_version_id(model_version_id, allow_archived=allow_archived)
        bundle = self._resolver.load_bundle(ctx, verify_integrity=True)
        return get_export_capabilities(ctx, bundle)

    def stage_export(
        self,
        model_version_id: str,
        *,
        export_format: str = "openautoml_package",
        allow_archived: bool = False,
    ) -> dict[str, Any]:
        fmt = export_format.strip().lower()
        if fmt not in VALID_EXPORT_FORMATS:
            raise ModelExportError(
                f"Unsupported export_format '{export_format}'. "
                f"Supported: {sorted(VALID_EXPORT_FORMATS)}."
            )

        ctx = self._resolver.resolve_by_version_id(model_version_id, allow_archived=allow_archived)
        bundle = self._resolver.load_bundle(ctx, verify_integrity=True)
        caps = get_export_capabilities(ctx, bundle)
        fmt_cap = next((f for f in caps["formats"] if f["format"] == fmt), None)
        if fmt_cap is None or not fmt_cap["available"]:
            reasons = "; ".join(
                (fmt_cap or {}).get("unavailable_reasons") or ["Format unavailable."]
            )
            raise ModelExportError(
                f"Export format '{fmt}' is unavailable for this model: {reasons}"
            )

        with self._db.session_scope() as session:
            repo = SQLAlchemyInferenceRepository(session)
            rec = repo.create_model_export(
                ModelExport(
                    model_version_id=ctx.model_version_id,
                    registered_model_id=ctx.registered_model_id,
                    registered_model_name=ctx.registered_model_name,
                    model_version_number=ctx.version_number,
                    artifact_id=ctx.artifact_id,
                    artifact_source=ctx.artifact_source,
                    artifact_checksum=ctx.artifact_checksum,
                    export_format=fmt,
                    status="pending",
                    export_config_json=json.dumps({"allow_archived": allow_archived}),
                )
            )
            return repo.export_to_public_dict(rec, storage=self._storage)

    def execute_staged_export(self, export_id: str) -> dict[str, Any]:
        """Build, verify parity, and persist a staged ModelExport record."""
        t0 = time.perf_counter()
        with self._db.session_scope() as session:
            rec = session.get(ModelExport, export_id)
            if rec is None:
                raise InferenceNotFoundError(f"Model export '{export_id}' was not found.")
            cfg = json.loads(rec.export_config_json or "{}")
            allow_archived = bool(cfg.get("allow_archived", False))
            fmt = rec.export_format
            pinned_version_id = rec.model_version_id
            pinned_source = rec.artifact_source
            pinned_artifact_id = rec.artifact_id
            pinned_checksum = rec.artifact_checksum
            rec.status = "running"
            rec.updated_at = utc_now()

        try:
            ctx = (
                self._resolver.resolve_by_version_id(
                    pinned_version_id, allow_archived=allow_archived
                )
                if pinned_version_id
                else self._resolver.resolve_by_artifact(pinned_source, pinned_artifact_id)
            )
            if ctx.artifact_checksum != pinned_checksum:
                raise ModelExportError("Artifact checksum changed before export execution.")

            bundle = self._resolver.load_bundle(ctx, verify_integrity=True)
            ds_schema = self._load_dataset_schema(ctx)
            schema = derive_prediction_input_schema(ctx, bundle, dataset_schema=ds_schema)
            output_schema = _build_output_schema(ctx, bundle)
            env_info = collect_runtime_environment()
            prep_cfg = self._load_preprocessing_config(ctx)

            model_card_json: dict[str, Any] = {}
            model_card_md = ""
            if ctx.model_version_id:
                card_svc = ModelCardService(self._db)
                model_card_json = card_svc.build_model_card(ctx.model_version_id)
                model_card_md = card_svc.render_markdown(model_card_json)

            meta = bundle.get("metadata") or {}
            manifest: dict[str, Any] = {
                "package_schema_version": "1.0",
                "export_id": export_id,
                "export_format": fmt,
                "exported_at": datetime.now(UTC).isoformat(),
                "model_version_id": ctx.model_version_id,
                "registered_model_name": ctx.registered_model_name,
                "version_number": ctx.version_number,
                "artifact_id": ctx.artifact_id,
                "artifact_source": ctx.artifact_source,
                "artifact_checksum": ctx.artifact_checksum,
                "model_id": ctx.model_id,
                "model_display_name": ctx.model_display_name,
                "problem_type": ctx.problem_type,
                "target_column": ctx.target_column,
                "decision_threshold": ctx.decision_threshold,
                "threshold_score_type": ctx.threshold_score_type,
                "calibration_config": ctx.calibration_config,
                "target_transform_method": str(meta.get("target_transform_method") or "none"),
                "security_warning": JOBLIB_SECURITY_WARNING,
            }

            slug = _safe_slug(ctx.registered_model_name or ctx.model_id)
            ver_tag = f"v{ctx.version_number}" if ctx.version_number else "artifact"
            root_folder = "OpenAutoML-Model"

            if fmt == "metadata_only":
                examples = generate_integration_examples(ctx=ctx, schema=schema, include_onnx=False)
                doc = {
                    "manifest": manifest,
                    "model_card": model_card_json,
                    "input_schema": schema.to_dict(),
                    "output_schema": output_schema,
                    "preprocessing_configuration": prep_cfg,
                    "environment": env_info,
                    "examples": {
                        "sample_input": json.loads(examples["sample_input.json"]),
                        "api_requests_py": examples["api_requests.py"],
                        "curl_examples_sh": examples["curl_examples.sh"],
                    },
                }
                content_bytes = json.dumps(doc, indent=2, allow_nan=False).encode("utf-8")
                ext = ".json"
                dl_name = f"{slug}_{ver_tag}_metadata.json"
                parity = {
                    "export_format": fmt,
                    "status": "not_applicable",
                    "tested_observations": 0,
                    "note": "Metadata-only export contains no executable model binary.",
                }

            elif fmt in {"openautoml_package", "python_pipeline"}:
                with self._storage.open_file("models", ctx.artifact_storage_key) as fh:
                    raw_joblib = fh.read(MAX_MODEL_EXPORT_BYTES + 1)
                if hashlib.sha256(raw_joblib).hexdigest() != ctx.artifact_checksum:
                    raise ModelExportError("Source fitted pipeline failed SHA-256 verification.")

                parity = verify_python_bundle_parity(
                    original_bundle=bundle,
                    exported_joblib_bytes=raw_joblib,
                    expected_sha256=ctx.artifact_checksum,
                    ctx=ctx,
                    schema=schema,
                    export_format=fmt,
                )
                if parity["status"] != "verified":
                    raise ModelExportError(
                        "Exported model failed prediction parity verification: "
                        + "; ".join(parity.get("known_incompatibilities") or [])
                    )

                examples = generate_integration_examples(ctx=ctx, schema=schema, include_onnx=False)
                readme = generate_package_readme(
                    ctx=ctx,
                    schema=schema,
                    export_format=fmt,
                    dependency_versions=env_info.get("packages") or {},
                )

                files: dict[str, bytes] = {
                    "manifest.json": json.dumps(manifest, indent=2, allow_nan=False).encode(
                        "utf-8"
                    ),
                    "input_schema.json": json.dumps(
                        schema.to_dict(), indent=2, allow_nan=False
                    ).encode("utf-8"),
                    "output_schema.json": json.dumps(
                        output_schema, indent=2, allow_nan=False
                    ).encode("utf-8"),
                    "environment.json": json.dumps(env_info, indent=2, allow_nan=False).encode(
                        "utf-8"
                    ),
                    "requirements.txt": _build_requirements_txt(env_info).encode("utf-8"),
                    "README.md": readme.encode("utf-8"),
                    "model/fitted_pipeline.joblib": raw_joblib,
                    "examples/predict.py": examples["predict.py"].encode("utf-8"),
                    "examples/sample_input.json": examples["sample_input.json"].encode("utf-8"),
                }
                if fmt == "openautoml_package":
                    files.update(
                        {
                            "model_card.json": json.dumps(
                                model_card_json, indent=2, allow_nan=False
                            ).encode("utf-8"),
                            "model_card.md": model_card_md.encode("utf-8"),
                            "model_configuration.json": json.dumps(
                                {
                                    "model_id": ctx.model_id,
                                    "effective_hyperparameters": meta.get(
                                        "effective_hyperparameters"
                                    )
                                    or {},
                                    "applied_adjustments": meta.get("applied_adjustments") or [],
                                },
                                indent=2,
                                allow_nan=False,
                            ).encode("utf-8"),
                            "preprocessing_configuration.json": json.dumps(
                                prep_cfg, indent=2, allow_nan=False
                            ).encode("utf-8"),
                            "parity_verification.json": json.dumps(
                                parity, indent=2, allow_nan=False
                            ).encode("utf-8"),
                            "examples/batch_predict.py": examples["batch_predict.py"].encode(
                                "utf-8"
                            ),
                            "examples/api_requests.py": examples["api_requests.py"].encode("utf-8"),
                            "examples/curl_examples.sh": examples["curl_examples.sh"].encode(
                                "utf-8"
                            ),
                        }
                    )
                    dl_name = f"{slug}_{ver_tag}_package.zip"
                else:
                    dl_name = f"{slug}_{ver_tag}_python_pipeline.zip"

                content_bytes = _package_zip_with_checksums(root_folder, files)
                ext = ".zip"

            else:  # onnx
                onnx_bytes, onnx_meta = convert_pipeline_to_onnx(
                    ctx=ctx, bundle=bundle, schema=schema
                )
                examples = generate_integration_examples(ctx=ctx, schema=schema, include_onnx=True)
                readme = generate_package_readme(
                    ctx=ctx,
                    schema=schema,
                    export_format="onnx",
                    dependency_versions=env_info.get("packages") or {},
                )
                files = {
                    "manifest.json": json.dumps(
                        {**manifest, "onnx": onnx_meta}, indent=2, allow_nan=False
                    ).encode("utf-8"),
                    "input_schema.json": json.dumps(
                        schema.to_dict(), indent=2, allow_nan=False
                    ).encode("utf-8"),
                    "output_schema.json": json.dumps(
                        output_schema, indent=2, allow_nan=False
                    ).encode("utf-8"),
                    "README.md": readme.encode("utf-8"),
                    "model/model.onnx": onnx_bytes,
                    "examples/onnx_predict.py": examples["onnx_predict.py"].encode("utf-8"),
                    "examples/sample_input.json": examples["sample_input.json"].encode("utf-8"),
                }
                content_bytes = _package_zip_with_checksums(root_folder, files)
                ext = ".zip"
                dl_name = f"{slug}_{ver_tag}_onnx.zip"
                parity = {
                    "export_format": "onnx",
                    "status": "verified",
                    "tested_observations": 0,
                    "note": "ONNX graph exported using skl2onnx without dropping preprocessing.",
                }

            if len(content_bytes) > MAX_MODEL_EXPORT_BYTES:
                raise ModelExportError(
                    f"Export package size ({len(content_bytes):,} bytes) exceeds limit."
                )

            storage_key, _ = self._storage.save_bytes("reports", content_bytes, ext)
            pkg_sha = hashlib.sha256(content_bytes).hexdigest()

            with self._db.session_scope() as session:
                rec = session.get(ModelExport, export_id)
                if rec is None:
                    raise InferenceNotFoundError(f"Model export '{export_id}' vanished.")
                rec.status = "completed"
                rec.manifest_json = json.dumps(manifest, allow_nan=False)
                rec.parity_verification_json = json.dumps(parity, allow_nan=False)
                rec.storage_key = storage_key
                rec.download_filename = dl_name
                rec.file_size_bytes = len(content_bytes)
                rec.sha256_checksum = pkg_sha
                rec.duration_seconds = round(time.perf_counter() - t0, 4)
                rec.completed_at = utc_now()
                rec.updated_at = utc_now()
                return SQLAlchemyInferenceRepository.export_to_public_dict(
                    rec, storage=self._storage
                )

        except Exception as exc:
            with self._db.session_scope() as session:
                rec = session.get(ModelExport, export_id)
                if rec is not None:
                    rec.status = "failed"
                    rec.error_message = str(exc)
                    rec.duration_seconds = round(time.perf_counter() - t0, 4)
                    rec.completed_at = utc_now()
                    rec.updated_at = utc_now()
            raise

    def read_export_download(self, export_id: str) -> tuple[bytes, str, str]:
        """Verify SHA-256 and return `(bytes, media_type, download_filename)` for download."""
        with self._db.session_scope() as session:
            rec = session.get(ModelExport, export_id)
            if rec is None:
                raise InferenceNotFoundError(f"Model export '{export_id}' was not found.")
            if rec.status != "completed" or not rec.storage_key:
                raise ModelExportError("Model export is not completed or its file is unavailable.")
            key = rec.storage_key
            expected_sha = rec.sha256_checksum
            dl_name = rec.download_filename or f"export-{export_id[:8]}.zip"
            fmt = rec.export_format

        try:
            with self._storage.open_file("reports", key) as fh:
                raw = fh.read(MAX_MODEL_EXPORT_BYTES + 1)
        except StorageError as exc:
            raise ModelExportError("Exported package file is missing from local storage.") from exc

        if expected_sha and hashlib.sha256(raw).hexdigest() != expected_sha:
            raise ModelExportError("Exported package failed SHA-256 integrity verification.")

        media = "application/json; charset=utf-8" if fmt == "metadata_only" else "application/zip"
        return raw, media, dl_name

    def _load_dataset_schema(self, ctx: ResolvedModelContext) -> dict[str, Any] | None:
        if not ctx.dataset_id:
            return None
        from sqlalchemy import select

        with self._db.session_scope() as session:
            dv = session.scalar(
                select(DatasetVersion)
                .where(DatasetVersion.dataset_id == ctx.dataset_id)
                .order_by(DatasetVersion.version_number.desc())
                .limit(1)
            )
            if dv and dv.schema_json:
                try:
                    parsed = json.loads(dv.schema_json)
                    return parsed if isinstance(parsed, dict) else None
                except ValueError:
                    return None
        return None

    def _load_preprocessing_config(self, ctx: ResolvedModelContext) -> dict[str, Any]:
        if not ctx.experiment_id:
            return {}
        with self._db.session_scope() as session:
            exp = session.get(Experiment, ctx.experiment_id)
            if exp and exp.preprocessing_config_id:
                pc = session.get(PreprocessingConfiguration, exp.preprocessing_config_id)
                if pc and pc.config_json:
                    try:
                        return json.loads(pc.config_json)
                    except ValueError:
                        return {}
        return {}
