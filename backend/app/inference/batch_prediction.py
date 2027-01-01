"""Secure CSV/XLSX batch prediction upload and bounded chunked execution (Steps 10-11 / AML-130)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import time
from typing import Any, BinaryIO

import pandas as pd

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.storage import StorageError, StorageService, sanitize_filename
from app.inference.exceptions import BatchPredictionError, InferenceNotFoundError
from app.inference.input_schema import PredictionInputSchema, derive_prediction_input_schema
from app.inference.input_validation import validate_batch_dataframe
from app.inference.model_resolver import RegisteredModelResolver, ResolvedModelContext
from app.inference.predictor import predict_dataframe
from app.inference.warnings import evaluate_record_warnings
from app.ml_engine.dataset_loader import load_dataset
from app.ml_engine.exceptions import DatasetError
from app.models.dataset import utc_now
from app.models.inference import PredictionRun
from app.models.lifecycle import DatasetVersion
from app.repositories.inference_repository import SQLAlchemyInferenceRepository

SUPPORTED_BATCH_EXTENSIONS = frozenset({".csv", ".xlsx"})
DEFAULT_BATCH_CHUNK_SIZE = 500
MAX_RESULT_STORAGE_BYTES = 25 * 1024 * 1024  # 25 MiB cap for stored JSON result blob


def _load_dataset_schema_for_ctx(
    db_manager: DatabaseManager, ctx: ResolvedModelContext
) -> dict[str, Any] | None:
    if not ctx.dataset_id:
        return None
    with db_manager.session_scope() as session:
        from sqlalchemy import select

        dv = session.scalar(
            select(DatasetVersion)
            .where(DatasetVersion.dataset_id == ctx.dataset_id)
            .order_by(DatasetVersion.version_number.desc())
            .limit(1)
        )
        if dv is not None and dv.schema_json:
            try:
                parsed = json.loads(dv.schema_json)
                return parsed if isinstance(parsed, dict) else None
            except ValueError:
                return None
    return None


class BatchPredictionService:
    """Handles secure CSV/XLSX batch uploads, schema checks, chunked inference & previews."""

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

    def inspect_uploaded_batch_file(
        self,
        *,
        model_version_id: str,
        stream: BinaryIO,
        original_filename: str,
        allow_archived: bool = False,
    ) -> dict[str, Any]:
        """Validate a CSV/XLSX batch file safely and report detected columns vs model schema."""
        safe_name = sanitize_filename(original_filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_BATCH_EXTENSIONS:
            raise BatchPredictionError(
                f"Unsupported batch file format '{ext}'. Supported formats: .csv, .xlsx."
            )

        ctx = self._resolver.resolve_by_version_id(model_version_id, allow_archived=allow_archived)
        bundle = self._resolver.load_bundle(ctx)
        schema = derive_prediction_input_schema(
            ctx, bundle, dataset_schema=_load_dataset_schema_for_ctx(self._db, ctx)
        )

        temp_key: str | None = None
        try:
            stored = self._storage.save_stream(
                "temporary",
                stream,
                extension=ext,
                max_file_size_bytes=self._settings.max_upload_size_bytes,
            )
            temp_key = stored.storage_key
            path = self._storage.resolve_safe_path("temporary", temp_key)
            df = load_dataset(
                path,
                max_rows=self._settings.max_dataset_rows,
                max_columns=self._settings.max_dataset_columns,
                max_xlsx_uncompressed_bytes=self._settings.max_xlsx_uncompressed_mb * 1024 * 1024,
                max_xlsx_members=self._settings.max_xlsx_zip_members,
                max_xlsx_compression_ratio=self._settings.max_xlsx_compression_ratio,
            )
            detected = [str(c) for c in df.columns]
            required = schema.feature_names
            missing = [c for c in required if c not in detected]
            extra = [c for c in detected if c not in required]
            return {
                "filename": safe_name,
                "row_count": int(len(df)),
                "column_count": int(len(detected)),
                "detected_columns": detected,
                "required_features": required,
                "missing_features": missing,
                "extra_columns": extra,
                "target_column_present": ctx.target_column in detected,
                "ready_without_mapping": len(missing) == 0,
            }
        except (StorageError, DatasetError) as exc:
            raise BatchPredictionError(str(exc)) from exc
        finally:
            if temp_key:
                try:
                    self._storage.delete_file("temporary", temp_key)
                except StorageError:
                    pass

    def stage_batch_prediction(
        self,
        *,
        model_version_id: str,
        stream: BinaryIO,
        original_filename: str,
        failure_policy: str = "partial",
        column_mapping: dict[str, str] | None = None,
        extra_columns_policy: str = "ignore_extra",
        include_input_columns: bool = False,
        retain_raw_inputs: bool = False,
        allow_archived: bool = False,
    ) -> dict[str, Any]:
        """Validate & store batch input securely and create a pinned PredictionRun record."""
        if failure_policy not in {"strict", "partial"}:
            raise BatchPredictionError("failure_policy must be 'strict' or 'partial'.")
        safe_name = sanitize_filename(original_filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_BATCH_EXTENSIONS:
            raise BatchPredictionError(
                f"Unsupported batch file format '{ext}'. Supported formats: .csv, .xlsx."
            )

        # Pin to exact immutable model version & checksum before batch execution begins
        ctx = self._resolver.resolve_by_version_id(model_version_id, allow_archived=allow_archived)
        bundle = self._resolver.load_bundle(ctx)
        schema = derive_prediction_input_schema(
            ctx, bundle, dataset_schema=_load_dataset_schema_for_ctx(self._db, ctx)
        )

        stored_key: str | None = None
        try:
            stored = self._storage.save_stream(
                "temporary",
                stream,
                extension=ext,
                max_file_size_bytes=self._settings.max_upload_size_bytes,
            )
            stored_key = stored.storage_key
            path = self._storage.resolve_safe_path("temporary", stored_key)
            df = load_dataset(
                path,
                max_rows=self._settings.max_dataset_rows,
                max_columns=self._settings.max_dataset_columns,
                max_xlsx_uncompressed_bytes=self._settings.max_xlsx_uncompressed_mb * 1024 * 1024,
                max_xlsx_members=self._settings.max_xlsx_zip_members,
                max_xlsx_compression_ratio=self._settings.max_xlsx_compression_ratio,
            )
            if len(df) == 0:
                raise BatchPredictionError("Uploaded batch prediction file contains zero rows.")
            # Verify column mapping & required columns eagerly before queueing
            _, _, _ = validate_batch_dataframe(
                df.head(1),
                schema,
                column_mapping=column_mapping,
                extra_columns_policy=extra_columns_policy,
            )
        except (StorageError, DatasetError) as exc:
            if stored_key:
                try:
                    self._storage.delete_file("temporary", stored_key)
                except StorageError:
                    pass
            raise BatchPredictionError(str(exc)) from exc
        except Exception:
            if stored_key:
                try:
                    self._storage.delete_file("temporary", stored_key)
                except StorageError:
                    pass
            raise

        with self._db.session_scope() as session:
            repo = SQLAlchemyInferenceRepository(session)
            rec = repo.create_prediction_run(
                PredictionRun(
                    model_version_id=ctx.model_version_id,
                    registered_model_id=ctx.registered_model_id,
                    registered_model_name=ctx.registered_model_name,
                    model_version_number=ctx.version_number,
                    artifact_id=ctx.artifact_id,
                    artifact_source=ctx.artifact_source,
                    artifact_checksum=ctx.artifact_checksum,
                    experiment_id=ctx.experiment_id,
                    problem_type=ctx.problem_type,
                    target_column=ctx.target_column,
                    prediction_mode="batch",
                    failure_policy=failure_policy,
                    status="pending",
                    original_filename=safe_name,
                    input_row_count=int(len(df)),
                    retain_raw_inputs=bool(retain_raw_inputs),
                    include_input_columns_in_export=bool(include_input_columns),
                    input_storage_key=stored_key,
                    column_mapping_json=json.dumps(
                        {
                            "mapping": column_mapping or {},
                            "extra_columns_policy": extra_columns_policy,
                            "allow_archived": allow_archived,
                        }
                    ),
                )
            )
            return repo.prediction_to_public_dict(rec, storage=self._storage)

    def execute_staged_batch(
        self,
        prediction_id: str,
        *,
        chunk_size: int = DEFAULT_BATCH_CHUNK_SIZE,
        on_progress: Callable[[int, int], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Run bounded chunked prediction for a staged PredictionRun (pinned version/checksum)."""
        t0 = time.perf_counter()
        with self._db.session_scope() as session:
            rec = session.get(PredictionRun, prediction_id)
            if rec is None:
                raise InferenceNotFoundError(f"Prediction run '{prediction_id}' was not found.")
            if not rec.input_storage_key:
                raise BatchPredictionError("Batch prediction input file is no longer available.")
            input_key = rec.input_storage_key
            cfg = json.loads(rec.column_mapping_json or "{}")
            column_mapping = cfg.get("mapping") or None
            extra_policy = str(cfg.get("extra_columns_policy") or "ignore_extra")
            allow_archived = bool(cfg.get("allow_archived", False))
            failure_policy = rec.failure_policy
            include_inputs = bool(rec.include_input_columns_in_export)
            retain_inputs = bool(rec.retain_raw_inputs)
            pinned_version_id = rec.model_version_id
            pinned_artifact_source = rec.artifact_source
            pinned_artifact_id = rec.artifact_id
            pinned_checksum = rec.artifact_checksum
            rec.status = "running"
            rec.updated_at = utc_now()

        try:
            # Resolve pinned immutable version/artifact (NEVER mutable preferred alias)
            if pinned_version_id:
                ctx = self._resolver.resolve_by_version_id(
                    pinned_version_id, allow_archived=allow_archived
                )
            else:
                ctx = self._resolver.resolve_by_artifact(pinned_artifact_source, pinned_artifact_id)
            if ctx.artifact_checksum != pinned_checksum:
                raise BatchPredictionError(
                    "Pinned artifact checksum changed before batch execution; aborting."
                )

            bundle = self._resolver.load_bundle(ctx, verify_integrity=True)
            schema: PredictionInputSchema = derive_prediction_input_schema(
                ctx, bundle, dataset_schema=_load_dataset_schema_for_ctx(self._db, ctx)
            )

            path = self._storage.resolve_safe_path("temporary", input_key)
            df = load_dataset(
                path,
                max_rows=self._settings.max_dataset_rows,
                max_columns=self._settings.max_dataset_columns,
                max_xlsx_uncompressed_bytes=self._settings.max_xlsx_uncompressed_mb * 1024 * 1024,
                max_xlsx_members=self._settings.max_xlsx_zip_members,
                max_xlsx_compression_ratio=self._settings.max_xlsx_compression_ratio,
            )
            total_rows = int(len(df))
            valid_df, row_errors, ignored_extra = validate_batch_dataframe(
                df,
                schema,
                column_mapping=column_mapping,
                extra_columns_policy=extra_policy,
            )

            if failure_policy == "strict" and row_errors:
                first_err = row_errors[0]
                msg = (
                    f"Strict batch policy rejected upload: {len(row_errors)} of {total_rows} row(s) "
                    f"failed validation (first invalid row index: {first_err['row_index']})."
                )
                with self._db.session_scope() as session:
                    rec = session.get(PredictionRun, prediction_id)
                    if rec is not None:
                        rec.status = "failed"
                        rec.input_row_count = total_rows
                        rec.valid_row_count = len(valid_df)
                        rec.successful_row_count = 0
                        rec.failed_row_count = len(row_errors)
                        rec.error_message = msg
                        rec.duration_seconds = round(time.perf_counter() - t0, 4)
                        rec.completed_at = utc_now()
                        rec.updated_at = utc_now()
                        return SQLAlchemyInferenceRepository.prediction_to_public_dict(
                            rec, storage=self._storage
                        )
                raise BatchPredictionError(msg)

            # Build per-row result slot preserving exact original row order 0..total_rows-1
            error_by_row: dict[int, list[dict[str, str]]] = {
                int(item["row_index"]): list(item["errors"]) for item in row_errors
            }
            rows_out: list[dict[str, Any] | None] = [None] * total_rows
            warning_counts: dict[str, int] = {}

            for r_idx, errs in error_by_row.items():
                rows_out[r_idx] = {
                    "row_index": r_idx,
                    "status": "error",
                    "prediction": None,
                    "probabilities": None,
                    "errors": errs,
                    "warnings": [],
                }

            eff_chunk = max(1, int(chunk_size))
            valid_indices = list(valid_df.index)
            processed = 0
            cancelled = False

            for start in range(0, len(valid_indices), eff_chunk):
                if should_cancel is not None and should_cancel():
                    cancelled = True
                    break
                chunk_indices = valid_indices[start : start + eff_chunk]
                chunk_df = valid_df.loc[chunk_indices]
                preds = predict_dataframe(chunk_df, ctx=ctx, bundle=bundle, schema=schema)

                for r_idx, pred_obj, raw_row in zip(
                    chunk_indices, preds, chunk_df.to_dict(orient="records"), strict=True
                ):
                    warns = evaluate_record_warnings(
                        raw_row,
                        schema,
                        ignored_extra_fields=ignored_extra if r_idx == valid_indices[0] else None,
                    )
                    for w in warns:
                        code = str(w.get("code", "WARNING"))
                        warning_counts[code] = warning_counts.get(code, 0) + 1
                    row_entry: dict[str, Any] = {
                        "row_index": int(r_idx),
                        "status": "ok",
                        "prediction": pred_obj["prediction"],
                        "probabilities": pred_obj.get("probabilities"),
                        "errors": [],
                        "warnings": warns,
                    }
                    if include_inputs:
                        row_entry["inputs"] = {
                            k: (None if pd.isna(v) else v) for k, v in raw_row.items()
                        }
                    rows_out[int(r_idx)] = row_entry
                processed += len(chunk_indices)
                if on_progress is not None:
                    on_progress(processed, len(valid_indices))

            if cancelled:
                with self._db.session_scope() as session:
                    rec = session.get(PredictionRun, prediction_id)
                    if rec is not None:
                        rec.status = "cancelled"
                        rec.duration_seconds = round(time.perf_counter() - t0, 4)
                        rec.completed_at = utc_now()
                        rec.updated_at = utc_now()
                        return SQLAlchemyInferenceRepository.prediction_to_public_dict(
                            rec, storage=self._storage
                        )
                raise BatchPredictionError("Batch prediction cancelled.")

            final_rows = [r for r in rows_out if r is not None]
            result_payload = {
                "prediction_id": prediction_id,
                "model_version_id": ctx.model_version_id,
                "artifact_id": ctx.artifact_id,
                "artifact_checksum": ctx.artifact_checksum,
                "problem_type": ctx.problem_type,
                "target_column": ctx.target_column,
                "include_input_columns": include_inputs,
                "generated_at": datetime.now(UTC).isoformat(),
                "total_rows": total_rows,
                "successful_rows": len(valid_indices),
                "failed_rows": len(row_errors),
                "rows": final_rows,
            }
            encoded = json.dumps(result_payload, allow_nan=False).encode("utf-8")
            if len(encoded) > MAX_RESULT_STORAGE_BYTES:
                raise BatchPredictionError(
                    f"Batch prediction output ({len(encoded):,} bytes) exceeds storage limit "
                    f"({MAX_RESULT_STORAGE_BYTES:,} bytes)."
                )
            res_key, _ = self._storage.save_bytes("reports", encoded, ".json")
            res_sha = hashlib.sha256(encoded).hexdigest()

            warnings_summary = [
                {"code": code, "count": count} for code, count in sorted(warning_counts.items())
            ]
            final_status = (
                "partially_completed"
                if (len(row_errors) > 0 and len(valid_indices) > 0)
                else ("failed" if len(valid_indices) == 0 else "completed")
            )

            with self._db.session_scope() as session:
                rec = session.get(PredictionRun, prediction_id)
                if rec is None:
                    raise InferenceNotFoundError(f"Prediction run '{prediction_id}' vanished.")
                rec.status = final_status
                rec.input_row_count = total_rows
                rec.valid_row_count = len(valid_indices)
                rec.successful_row_count = len(valid_indices)
                rec.failed_row_count = len(row_errors)
                rec.result_storage_key = res_key
                rec.result_sha256 = res_sha
                rec.result_size_bytes = len(encoded)
                rec.warnings_summary_json = json.dumps(warnings_summary)
                rec.result_summary_json = json.dumps(
                    {
                        "total_rows": total_rows,
                        "successful_rows": len(valid_indices),
                        "failed_rows": len(row_errors),
                        "ignored_extra_columns": ignored_extra,
                    }
                )
                rec.duration_seconds = round(time.perf_counter() - t0, 4)
                rec.completed_at = utc_now()
                rec.updated_at = utc_now()
                if not retain_inputs:
                    rec.input_storage_key = None
                return SQLAlchemyInferenceRepository.prediction_to_public_dict(
                    rec, storage=self._storage
                )

        except Exception as exc:
            with self._db.session_scope() as session:
                rec = session.get(PredictionRun, prediction_id)
                if rec is not None and rec.status not in {"failed", "cancelled"}:
                    rec.status = "failed"
                    rec.error_message = str(exc)
                    rec.duration_seconds = round(time.perf_counter() - t0, 4)
                    rec.completed_at = utc_now()
                    rec.updated_at = utc_now()
            raise
        finally:
            if not retain_inputs:
                try:
                    self._storage.delete_file("temporary", input_key)
                except StorageError:
                    pass

    def load_batch_results_payload(self, prediction_id: str) -> dict[str, Any]:
        """Load and verify the SHA-256-checked stored batch result payload."""
        with self._db.session_scope() as session:
            rec = session.get(PredictionRun, prediction_id)
            if rec is None:
                raise InferenceNotFoundError(f"Prediction run '{prediction_id}' was not found.")
            if not rec.result_storage_key:
                raise BatchPredictionError(
                    "Prediction results are not available (run incomplete or artifact deleted)."
                )
            key = rec.result_storage_key
            expected_sha = rec.result_sha256

        try:
            with self._storage.open_file("reports", key) as fh:
                raw = fh.read(MAX_RESULT_STORAGE_BYTES + 1)
        except StorageError as exc:
            raise BatchPredictionError("Stored prediction results file is unavailable.") from exc

        if expected_sha and hashlib.sha256(raw).hexdigest() != expected_sha:
            raise BatchPredictionError("Stored prediction results failed SHA-256 integrity check.")
        return json.loads(raw.decode("utf-8"))

    def get_batch_results_page(
        self, prediction_id: str, *, limit: int = 50, offset: int = 0
    ) -> dict[str, Any]:
        """Return a bounded paginated slice of batch prediction rows."""
        payload = self.load_batch_results_payload(prediction_id)
        rows = payload.get("rows") or []
        bounded_limit = min(max(int(limit), 1), 200)
        bounded_offset = max(int(offset), 0)
        sliced = rows[bounded_offset : bounded_offset + bounded_limit]
        return {
            "prediction_id": prediction_id,
            "model_version_id": payload.get("model_version_id"),
            "artifact_id": payload.get("artifact_id"),
            "problem_type": payload.get("problem_type"),
            "target_column": payload.get("target_column"),
            "total_rows": len(rows),
            "successful_rows": payload.get("successful_rows", 0),
            "failed_rows": payload.get("failed_rows", 0),
            "limit": bounded_limit,
            "offset": bounded_offset,
            "has_more": bounded_offset + bounded_limit < len(rows),
            "rows": sliced,
        }
