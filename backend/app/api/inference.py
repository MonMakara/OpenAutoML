"""REST API router for Milestone 13: Local Predictions, Batch Inference & Model Exports (Steps 9 & 22)."""

from __future__ import annotations

import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import Response

from app.inference.model_resolver import BoundedArtifactModelCache
from app.schemas import ErrorResponse
from app.schemas.inference import (
    ExplainPredictionRequest,
    ModelExportCreateRequest,
    RegisteredModelPredictRequest,
    SinglePredictionRequest,
)
from app.services.exceptions import ServiceError
from app.services.inference_service import InferenceApplicationService

router = APIRouter(tags=["inference", "exports"])

_COMMON_ERRORS = {
    400: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    500: {"model": ErrorResponse},
}

_SAFE_DOWNLOAD_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}


def _get_inference_service(request: Request) -> InferenceApplicationService:
    cache = getattr(request.app.state, "inference_model_cache", None)
    if cache is None:
        cache = BoundedArtifactModelCache(max_entries=8)
        request.app.state.inference_model_cache = cache
    return InferenceApplicationService(
        db_manager=request.app.state.db_manager,
        storage_service=request.app.state.storage_service,
        settings=request.app.state.settings,
        unified_job_runtime=getattr(request.app.state, "unified_job_runtime", None),
        model_cache=cache,
    )


# ---------------------------------------------------------------------------
# Model Input Schema, Single Prediction & Local Explanations
# ---------------------------------------------------------------------------


@router.get("/api/models/versions/{version_id}/input-schema", responses=_COMMON_ERRORS)
def get_version_input_schema_endpoint(
    version_id: str,
    allow_archived: Annotated[bool, Query()] = False,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.get_version_input_schema(version_id, allow_archived=allow_archived)


@router.post("/api/models/versions/{version_id}/predict", responses=_COMMON_ERRORS)
def predict_single_version_endpoint(
    version_id: str,
    payload: SinglePredictionRequest,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.predict_version(version_id, **payload.model_dump())


@router.post("/api/models/registry/{model_id}/predict", responses=_COMMON_ERRORS)
def predict_registered_model_endpoint(
    model_id: str,
    payload: RegisteredModelPredictRequest,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.predict_registered_model(model_id, **payload.model_dump())


@router.post("/api/models/versions/{version_id}/explain-prediction", responses=_COMMON_ERRORS)
def explain_single_prediction_endpoint(
    version_id: str,
    payload: ExplainPredictionRequest,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.explain_version_prediction(version_id, **payload.model_dump())


# ---------------------------------------------------------------------------
# Batch Prediction Upload, Inspection, Execution, Results, Download & History
# ---------------------------------------------------------------------------


@router.post("/api/models/versions/{version_id}/batch-predict/inspect", responses=_COMMON_ERRORS)
def inspect_batch_upload_endpoint(
    version_id: str,
    file: UploadFile = File(...),  # noqa: B008
    allow_archived: Annotated[bool, Form()] = False,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.inspect_batch_upload(
        version_id,
        stream=file.file,
        original_filename=file.filename or "batch.csv",
        allow_archived=allow_archived,
    )


@router.post(
    "/api/models/versions/{version_id}/batch-predict", status_code=201, responses=_COMMON_ERRORS
)
def submit_batch_prediction_endpoint(
    version_id: str,
    file: UploadFile = File(...),  # noqa: B008
    failure_policy: Annotated[str, Form()] = "partial",
    column_mapping_json: Annotated[str, Form()] = "{}",
    extra_columns_policy: Annotated[str, Form()] = "ignore_extra",
    include_input_columns: Annotated[bool, Form()] = False,
    retain_raw_inputs: Annotated[bool, Form()] = False,
    background: Annotated[bool, Form()] = True,
    allow_archived: Annotated[bool, Form()] = False,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    try:
        parsed_map = json.loads(column_mapping_json or "{}")
        if not isinstance(parsed_map, dict):
            raise ValueError("column_mapping_json must decode to a JSON object.")
        col_mapping = {str(k): str(v) for k, v in parsed_map.items()}
    except ValueError as exc:
        raise ServiceError(
            f"Invalid column_mapping_json: {exc}",
            code="INFERENCE_VALIDATION_ERROR",
            status_code=422,
        ) from exc

    return service.submit_batch_prediction(
        version_id,
        stream=file.file,
        original_filename=file.filename or "batch.csv",
        failure_policy=failure_policy,
        column_mapping=col_mapping or None,
        extra_columns_policy=extra_columns_policy,
        include_input_columns=include_input_columns,
        retain_raw_inputs=retain_raw_inputs,
        background=background,
        allow_archived=allow_archived,
    )


@router.get("/api/predictions", responses=_COMMON_ERRORS)
def list_predictions_endpoint(
    model_version_id: Annotated[str | None, Query()] = None,
    registered_model_id: Annotated[str | None, Query()] = None,
    prediction_mode: Annotated[str | None, Query()] = None,
    status: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.list_predictions(
        model_version_id=model_version_id,
        registered_model_id=registered_model_id,
        prediction_mode=prediction_mode,
        status=status,
        limit=limit,
        offset=offset,
    )


@router.get("/api/predictions/{prediction_id}", responses=_COMMON_ERRORS)
def get_prediction_endpoint(
    prediction_id: str,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.get_prediction(prediction_id)


@router.get("/api/predictions/{prediction_id}/status", responses=_COMMON_ERRORS)
def get_prediction_status_endpoint(
    prediction_id: str,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.get_prediction_status(prediction_id)


@router.get("/api/predictions/{prediction_id}/results", responses=_COMMON_ERRORS)
def get_prediction_results_endpoint(
    prediction_id: str,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.get_prediction_results(prediction_id, limit=limit, offset=offset)


@router.get("/api/predictions/{prediction_id}/download", responses=_COMMON_ERRORS)
def download_prediction_results_endpoint(
    prediction_id: str,
    format: Annotated[str, Query()] = "csv",
    include_input_columns: Annotated[bool, Query()] = False,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> Response:
    data, media_type, filename = service.download_prediction_results(
        prediction_id,
        export_format=format,
        include_input_columns=include_input_columns,
    )
    headers = {
        **_SAFE_DOWNLOAD_HEADERS,
        "Content-Disposition": f'attachment; filename="{filename}"',
    }
    return Response(content=data, media_type=media_type, headers=headers)


@router.delete("/api/predictions/{prediction_id}", responses=_COMMON_ERRORS)
def delete_prediction_endpoint(
    prediction_id: str,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.delete_prediction(prediction_id)


# ---------------------------------------------------------------------------
# Model Export Capabilities, Creation, Examples, History & Downloads
# ---------------------------------------------------------------------------


@router.get("/api/models/versions/{version_id}/export-formats", responses=_COMMON_ERRORS)
def list_export_formats_endpoint(
    version_id: str,
    allow_archived: Annotated[bool, Query()] = False,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.list_export_formats(version_id, allow_archived=allow_archived)


@router.get("/api/models/versions/{version_id}/integration-examples", responses=_COMMON_ERRORS)
def get_integration_examples_endpoint(
    version_id: str,
    allow_archived: Annotated[bool, Query()] = False,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.get_integration_examples(version_id, allow_archived=allow_archived)


@router.post("/api/models/versions/{version_id}/exports", status_code=201, responses=_COMMON_ERRORS)
def create_model_export_endpoint(
    version_id: str,
    payload: ModelExportCreateRequest,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.create_model_export(version_id, **payload.model_dump())


@router.get("/api/model-exports", responses=_COMMON_ERRORS)
def list_model_exports_endpoint(
    model_version_id: Annotated[str | None, Query()] = None,
    registered_model_id: Annotated[str | None, Query()] = None,
    export_format: Annotated[str | None, Query()] = None,
    status: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.list_model_exports(
        model_version_id=model_version_id,
        registered_model_id=registered_model_id,
        export_format=export_format,
        status=status,
        limit=limit,
        offset=offset,
    )


@router.get("/api/model-exports/{export_id}", responses=_COMMON_ERRORS)
def get_model_export_endpoint(
    export_id: str,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.get_model_export(export_id)


@router.get("/api/model-exports/{export_id}/download", responses=_COMMON_ERRORS)
def download_model_export_endpoint(
    export_id: str,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> Response:
    data, media_type, filename = service.download_model_export(export_id)
    headers = {
        **_SAFE_DOWNLOAD_HEADERS,
        "Content-Disposition": f'attachment; filename="{filename}"',
    }
    return Response(content=data, media_type=media_type, headers=headers)


@router.delete("/api/model-exports/{export_id}", responses=_COMMON_ERRORS)
def delete_model_export_endpoint(
    export_id: str,
    service: InferenceApplicationService = Depends(_get_inference_service),  # noqa: B008
) -> dict[str, Any]:
    return service.delete_model_export(export_id)
