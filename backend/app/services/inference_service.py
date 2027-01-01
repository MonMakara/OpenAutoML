"""Application service facade bridging FastAPI inference routes to pure app.inference domain."""

from __future__ import annotations

from collections.abc import Callable
import json
from typing import Any, BinaryIO, TypeVar

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.storage import StorageError, StorageService
from app.inference.batch_prediction import BatchPredictionService, _load_dataset_schema_for_ctx
from app.inference.examples_gen import generate_integration_examples
from app.inference.exceptions import (
    BatchPredictionError,
    InferenceArtifactError,
    InferenceError,
    InferenceNotFoundError,
    InferenceValidationError,
    ModelExportError,
    ModelResolutionError,
    OnnxExportUnavailableError,
)
from app.inference.explanations import explain_single_prediction
from app.inference.exporter import ModelExportService
from app.inference.input_schema import derive_prediction_input_schema
from app.inference.model_resolver import (
    BoundedArtifactModelCache,
    RegisteredModelResolver,
    ResolvedModelContext,
)
from app.inference.onnx_export import is_onnx_available
from app.inference.predictor import predict_single_record
from app.inference.result_exporter import export_prediction_results
from app.jobs.models import JobSubmissionSpec, JobType
from app.models.dataset import utc_now
from app.models.inference import ModelExport, PredictionRun
from app.repositories.inference_repository import SQLAlchemyInferenceRepository
from app.services.exceptions import ServiceError
from app.services.unified_job_runtime import UnifiedJobRuntime

_T = TypeVar("_T")


def _translate(fn: Callable[[], _T]) -> _T:
    try:
        return fn()
    except InferenceNotFoundError as exc:
        raise ServiceError(str(exc), code="INFERENCE_NOT_FOUND", status_code=404) from exc
    except InferenceValidationError as exc:
        detail = str(exc)
        if exc.field_errors:
            summary = "; ".join(f"{e['field']}: {e['message']}" for e in exc.field_errors[:6])
            detail = f"{detail} ({summary})"
        raise ServiceError(detail, code="INFERENCE_VALIDATION_ERROR", status_code=422) from exc
    except OnnxExportUnavailableError as exc:
        raise ServiceError(str(exc), code="ONNX_EXPORT_UNAVAILABLE", status_code=422) from exc
    except ModelResolutionError as exc:
        raise ServiceError(str(exc), code="MODEL_RESOLUTION_ERROR", status_code=409) from exc
    except InferenceArtifactError as exc:
        raise ServiceError(str(exc), code="ARTIFACT_INTEGRITY_ERROR", status_code=409) from exc
    except BatchPredictionError as exc:
        raise ServiceError(str(exc), code="BATCH_PREDICTION_ERROR", status_code=400) from exc
    except ModelExportError as exc:
        raise ServiceError(str(exc), code="MODEL_EXPORT_ERROR", status_code=400) from exc
    except InferenceError as exc:
        raise ServiceError(str(exc), code="INFERENCE_ERROR", status_code=400) from exc
    except StorageError as exc:
        raise ServiceError(str(exc), code="STORAGE_ERROR", status_code=400) from exc


class InferenceApplicationService:
    """Coordinates local predictions, batch inference, explanations, history, and model exports."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        storage_service: StorageService,
        settings: Settings,
        unified_job_runtime: UnifiedJobRuntime | None = None,
        model_cache: BoundedArtifactModelCache | None = None,
    ) -> None:
        self._db = db_manager
        self._storage = storage_service
        self._settings = settings
        self._runtime = unified_job_runtime
        self._resolver = RegisteredModelResolver(
            db_manager=db_manager,
            storage_service=storage_service,
            cache=model_cache,
        )
        self._batch = BatchPredictionService(
            db_manager=db_manager,
            storage_service=storage_service,
            settings=settings,
            resolver=self._resolver,
        )
        self._exporter = ModelExportService(
            db_manager=db_manager,
            storage_service=storage_service,
            settings=settings,
            resolver=self._resolver,
        )

    def _schema_and_bundle(self, ctx: ResolvedModelContext) -> tuple[dict[str, Any], Any]:
        bundle = self._resolver.load_bundle(ctx, verify_integrity=True)
        ds_schema = _load_dataset_schema_for_ctx(self._db, ctx)
        schema = derive_prediction_input_schema(ctx, bundle, dataset_schema=ds_schema)
        return bundle, schema

    # --- Input Schema ---
    def get_version_input_schema(
        self, version_id: str, *, allow_archived: bool = False
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            ctx = self._resolver.resolve_by_version_id(version_id, allow_archived=allow_archived)
            _, schema = self._schema_and_bundle(ctx)
            out = schema.to_dict()
            out["model"] = ctx.to_public_dict()
            return out

        return _translate(_op)

    # --- Single Prediction ---
    def predict_version(
        self,
        version_id: str,
        *,
        features: dict[str, Any],
        extra_columns_policy: str = "reject_unknown",
        decision_threshold: float | None = None,
        retain_raw_inputs: bool = False,
        record_history: bool = True,
        allow_archived: bool = False,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            ctx = self._resolver.resolve_by_version_id(version_id, allow_archived=allow_archived)
            return self._execute_single(
                ctx=ctx,
                features=features,
                extra_columns_policy=extra_columns_policy,
                decision_threshold=decision_threshold,
                retain_raw_inputs=retain_raw_inputs,
                record_history=record_history,
            )

        return _translate(_op)

    def predict_registered_model(
        self,
        model_id: str,
        *,
        version_number: int | None = None,
        features: dict[str, Any],
        extra_columns_policy: str = "reject_unknown",
        decision_threshold: float | None = None,
        retain_raw_inputs: bool = False,
        record_history: bool = True,
        allow_archived: bool = False,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            ctx = self._resolver.resolve_by_registered_model(
                model_id, version_number=version_number, allow_archived=allow_archived
            )
            return self._execute_single(
                ctx=ctx,
                features=features,
                extra_columns_policy=extra_columns_policy,
                decision_threshold=decision_threshold,
                retain_raw_inputs=retain_raw_inputs,
                record_history=record_history,
            )

        return _translate(_op)

    def _execute_single(
        self,
        *,
        ctx: ResolvedModelContext,
        features: dict[str, Any],
        extra_columns_policy: str,
        decision_threshold: float | None,
        retain_raw_inputs: bool,
        record_history: bool,
    ) -> dict[str, Any]:
        bundle, schema = self._schema_and_bundle(ctx)
        result = predict_single_record(
            features,
            ctx=ctx,
            bundle=bundle,
            schema=schema,
            extra_columns_policy=extra_columns_policy,
            decision_threshold_override=decision_threshold,
        )
        result["resolution_source"] = ctx.resolution_source
        result["registered_model_name"] = ctx.registered_model_name
        result["version_number"] = ctx.version_number

        if record_history:
            summary_payload: dict[str, Any] = {
                "prediction": result.get("prediction"),
                "probabilities": result.get("probabilities"),
                "probability_source": result.get("probability_source"),
                "decision_threshold_applied": result.get("decision_threshold_applied"),
            }
            if retain_raw_inputs:
                summary_payload["retained_inputs"] = {
                    k: features.get(k) for k in schema.feature_names
                }
            raw_warnings = result.get("warnings") or []
            persisted_warnings = (
                raw_warnings
                if retain_raw_inputs
                else [
                    {
                        "code": w.get("code"),
                        "severity": w.get("severity"),
                        "feature": w.get("feature"),
                    }
                    for w in raw_warnings
                    if isinstance(w, dict)
                ]
            )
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
                        prediction_mode="single",
                        failure_policy="strict",
                        status="completed",
                        input_row_count=1,
                        valid_row_count=1,
                        successful_row_count=1,
                        failed_row_count=0,
                        retain_raw_inputs=bool(retain_raw_inputs),
                        warnings_summary_json=json.dumps(persisted_warnings),
                        result_summary_json=json.dumps(summary_payload, allow_nan=False),
                        duration_seconds=round(float(result.get("duration_ms") or 0.0) / 1000.0, 6),
                        completed_at=utc_now(),
                    )
                )
                result["prediction_id"] = rec.id
        return result

    # --- Local Explanation ---
    def explain_version_prediction(
        self,
        version_id: str,
        *,
        features: dict[str, Any],
        method: str = "auto",
        target_class: str | None = None,
        extra_columns_policy: str = "reject_unknown",
        allow_archived: bool = False,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            ctx = self._resolver.resolve_by_version_id(version_id, allow_archived=allow_archived)
            bundle, schema = self._schema_and_bundle(ctx)
            return explain_single_prediction(
                features,
                ctx=ctx,
                bundle=bundle,
                schema=schema,
                db_manager=self._db,
                storage=self._storage,
                settings=self._settings,
                method=method,
                target_class=target_class,
                extra_columns_policy=extra_columns_policy,
            )

        return _translate(_op)

    # --- Batch Prediction ---
    def inspect_batch_upload(
        self,
        version_id: str,
        *,
        stream: BinaryIO,
        original_filename: str,
        allow_archived: bool = False,
    ) -> dict[str, Any]:
        return _translate(
            lambda: self._batch.inspect_uploaded_batch_file(
                model_version_id=version_id,
                stream=stream,
                original_filename=original_filename,
                allow_archived=allow_archived,
            )
        )

    def submit_batch_prediction(
        self,
        version_id: str,
        *,
        stream: BinaryIO,
        original_filename: str,
        failure_policy: str = "partial",
        column_mapping: dict[str, str] | None = None,
        extra_columns_policy: str = "ignore_extra",
        include_input_columns: bool = False,
        retain_raw_inputs: bool = False,
        background: bool = True,
        allow_archived: bool = False,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            staged = self._batch.stage_batch_prediction(
                model_version_id=version_id,
                stream=stream,
                original_filename=original_filename,
                failure_policy=failure_policy,
                column_mapping=column_mapping,
                extra_columns_policy=extra_columns_policy,
                include_input_columns=include_input_columns,
                retain_raw_inputs=retain_raw_inputs,
                allow_archived=allow_archived,
            )
            pred_id = staged["id"]
            if background and self._runtime is not None:
                job_id, _ = self._runtime.submit_job(
                    JobSubmissionSpec(
                        job_type=JobType.REPORT_GENERATION,
                        display_name=f"Batch prediction ({original_filename})",
                        entity_id=pred_id,
                        experiment_id=staged.get("experiment_id"),
                        request_config={"task_kind": "batch_prediction", "prediction_id": pred_id},
                    )
                )
                with self._db.session_scope() as session:
                    rec = session.get(PredictionRun, pred_id)
                    if rec is not None:
                        rec.background_job_id = job_id
                        if rec.status == "pending":
                            rec.status = "queued"
                        return SQLAlchemyInferenceRepository.prediction_to_public_dict(
                            rec, storage=self._storage
                        )
            return self._batch.execute_staged_batch(pred_id)

        return _translate(_op)

    def list_predictions(
        self,
        *,
        model_version_id: str | None = None,
        registered_model_id: str | None = None,
        prediction_mode: str | None = None,
        status: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            with self._db.session_scope() as session:
                repo = SQLAlchemyInferenceRepository(session)
                rows, total = repo.list_prediction_runs(
                    model_version_id=model_version_id,
                    registered_model_id=registered_model_id,
                    prediction_mode=prediction_mode,
                    status=status,
                    limit=limit,
                    offset=offset,
                )
                items = [repo.prediction_to_public_dict(r, storage=self._storage) for r in rows]
            return {
                "items": items,
                "total": total,
                "limit": limit,
                "offset": offset,
                "has_more": offset + len(items) < total,
            }

        return _translate(_op)

    def get_prediction(self, prediction_id: str) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            with self._db.session_scope() as session:
                repo = SQLAlchemyInferenceRepository(session)
                rec = repo.get_prediction_run(prediction_id)
                if rec is None:
                    raise InferenceNotFoundError(f"Prediction run '{prediction_id}' was not found.")
                return repo.prediction_to_public_dict(rec, storage=self._storage)

        return _translate(_op)

    def get_prediction_status(self, prediction_id: str) -> dict[str, Any]:
        rec = self.get_prediction(prediction_id)
        return {
            "id": rec["id"],
            "status": rec["status"],
            "prediction_mode": rec["prediction_mode"],
            "background_job_id": rec["background_job_id"],
            "input_row_count": rec["input_row_count"],
            "valid_row_count": rec["valid_row_count"],
            "successful_row_count": rec["successful_row_count"],
            "failed_row_count": rec["failed_row_count"],
            "result_available": rec["result_available"],
            "error_message": rec["error_message"],
            "duration_seconds": rec["duration_seconds"],
        }

    def get_prediction_results(
        self, prediction_id: str, *, limit: int = 50, offset: int = 0
    ) -> dict[str, Any]:
        return _translate(
            lambda: self._batch.get_batch_results_page(prediction_id, limit=limit, offset=offset)
        )

    def download_prediction_results(
        self,
        prediction_id: str,
        *,
        export_format: str = "csv",
        include_input_columns: bool = False,
    ) -> tuple[bytes, str, str]:
        def _op() -> tuple[bytes, str, str]:
            payload = self._batch.load_batch_results_payload(prediction_id)
            return export_prediction_results(
                payload,
                export_format=export_format,
                include_input_columns=include_input_columns,
            )

        return _translate(_op)

    def delete_prediction(self, prediction_id: str) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            with self._db.session_scope() as session:
                repo = SQLAlchemyInferenceRepository(session)
                deleted = repo.delete_prediction_run(prediction_id, storage=self._storage)
                if not deleted:
                    raise InferenceNotFoundError(f"Prediction run '{prediction_id}' was not found.")
                return {"deleted": True, "prediction_id": prediction_id}

        return _translate(_op)

    # --- Model Exports & Integration Examples ---
    def list_export_formats(
        self, version_id: str, *, allow_archived: bool = False
    ) -> dict[str, Any]:
        return _translate(
            lambda: self._exporter.list_export_formats(version_id, allow_archived=allow_archived)
        )

    def get_integration_examples(
        self, version_id: str, *, allow_archived: bool = False
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            ctx = self._resolver.resolve_by_version_id(version_id, allow_archived=allow_archived)
            _, schema = self._schema_and_bundle(ctx)
            examples = generate_integration_examples(
                ctx=ctx, schema=schema, include_onnx=is_onnx_available()
            )
            return {
                "model_version_id": ctx.model_version_id,
                "artifact_id": ctx.artifact_id,
                "problem_type": ctx.problem_type,
                "examples": examples,
            }

        return _translate(_op)

    def create_model_export(
        self,
        version_id: str,
        *,
        export_format: str = "openautoml_package",
        background: bool = False,
        allow_archived: bool = False,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            staged = self._exporter.stage_export(
                version_id, export_format=export_format, allow_archived=allow_archived
            )
            exp_id = staged["id"]
            if background and self._runtime is not None:
                job_id, _ = self._runtime.submit_job(
                    JobSubmissionSpec(
                        job_type=JobType.REPORT_GENERATION,
                        display_name=f"Model export ({export_format})",
                        entity_id=exp_id,
                        request_config={"task_kind": "model_export", "export_id": exp_id},
                    )
                )
                with self._db.session_scope() as session:
                    rec = session.get(ModelExport, exp_id)
                    if rec is not None:
                        rec.background_job_id = job_id
                        if rec.status == "pending":
                            rec.status = "queued"
                        return SQLAlchemyInferenceRepository.export_to_public_dict(
                            rec, storage=self._storage
                        )
            return self._exporter.execute_staged_export(exp_id)

        return _translate(_op)

    def list_model_exports(
        self,
        *,
        model_version_id: str | None = None,
        registered_model_id: str | None = None,
        export_format: str | None = None,
        status: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            with self._db.session_scope() as session:
                repo = SQLAlchemyInferenceRepository(session)
                rows, total = repo.list_model_exports(
                    model_version_id=model_version_id,
                    registered_model_id=registered_model_id,
                    export_format=export_format,
                    status=status,
                    limit=limit,
                    offset=offset,
                )
                items = [repo.export_to_public_dict(r, storage=self._storage) for r in rows]
            return {
                "items": items,
                "total": total,
                "limit": limit,
                "offset": offset,
                "has_more": offset + len(items) < total,
            }

        return _translate(_op)

    def get_model_export(self, export_id: str) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            with self._db.session_scope() as session:
                repo = SQLAlchemyInferenceRepository(session)
                rec = repo.get_model_export(export_id)
                if rec is None:
                    raise InferenceNotFoundError(f"Model export '{export_id}' was not found.")
                return repo.export_to_public_dict(rec, storage=self._storage)

        return _translate(_op)

    def download_model_export(self, export_id: str) -> tuple[bytes, str, str]:
        return _translate(lambda: self._exporter.read_export_download(export_id))

    def delete_model_export(self, export_id: str) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            with self._db.session_scope() as session:
                repo = SQLAlchemyInferenceRepository(session)
                deleted = repo.delete_model_export(export_id, storage=self._storage)
                if not deleted:
                    raise InferenceNotFoundError(f"Model export '{export_id}' was not found.")
                return {"deleted": True, "export_id": export_id}

        return _translate(_op)
