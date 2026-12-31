"""Model Evaluation & Comparison REST API endpoints (Step 22 / AML-090)."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, Response, status

from app.core.database import DatabaseManager
from app.core.storage import StorageService
from app.repositories.evaluation_repository import (
    DEFAULT_EVAL_LIST_LIMIT,
    MAX_EVAL_LIST_LIMIT,
)
from app.schemas import ErrorResponse
from app.schemas.evaluation import (
    EvaluationCancelResponse,
    EvaluationCompareRequest,
    EvaluationDetailResponse,
    EvaluationListResponse,
    EvaluationStatusResponse,
    EvaluationSubmitRequest,
)
from app.services.evaluation_executor import EvaluationJobManager
from app.services.evaluation_service import EvaluationService

router = APIRouter(tags=["evaluation"])

_COMMON_ERRORS = {
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    500: {"model": ErrorResponse},
}


def _get_evaluation_service(request: Request) -> EvaluationService:
    db_manager: DatabaseManager = request.app.state.db_manager
    storage_service: StorageService = request.app.state.storage_service
    job_manager: EvaluationJobManager = request.app.state.evaluation_executor
    return EvaluationService(
        db_manager=db_manager,
        storage_service=storage_service,
        job_manager=job_manager,
    )


@router.post(
    "/api/evaluations",
    response_model=EvaluationDetailResponse,
    status_code=status.HTTP_201_CREATED,
    responses=_COMMON_ERRORS,
)
def submit_evaluation_endpoint(
    payload: EvaluationSubmitRequest,
    response: Response,
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> EvaluationDetailResponse:
    """Validate, idempotently deduplicate, and submit a bounded model evaluation."""
    detail, reused = service.submit_evaluation(payload)
    if reused:
        response.status_code = status.HTTP_200_OK
    return detail


@router.get(
    "/api/evaluations",
    response_model=EvaluationListResponse,
    responses=_COMMON_ERRORS,
)
def list_evaluations_endpoint(
    experiment_id: Annotated[str | None, Query()] = None,
    dataset_id: Annotated[str | None, Query()] = None,
    problem_type: Annotated[str | None, Query()] = None,
    evaluation_source: Annotated[str | None, Query()] = None,
    eval_status: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_EVAL_LIST_LIMIT)] = DEFAULT_EVAL_LIST_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> EvaluationListResponse:
    """List persisted model evaluations with bounded pagination and filters."""
    return service.list_evaluations(
        experiment_id=experiment_id,
        dataset_id=dataset_id,
        problem_type=problem_type,
        evaluation_source=evaluation_source,
        status=eval_status,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/api/evaluations/test-usage",
    responses=_COMMON_ERRORS,
)
def get_held_out_test_usage_endpoint(
    dataset_id: Annotated[str, Query()],
    split_id: Annotated[str, Query()],
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> dict[str, Any]:
    """Inspect prior held-out test evaluations for a (dataset, split) before final confirmation."""
    return service.get_test_usage(dataset_id=dataset_id, split_id=split_id)


@router.post(
    "/api/evaluations/compare",
    responses=_COMMON_ERRORS,
)
def compare_models_endpoint(
    payload: EvaluationCompareRequest,
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> dict[str, Any]:
    """Compare compatible models across standard training runs, optimization runs & evaluations."""
    return service.compare_models(payload)


@router.get(
    "/api/evaluations/{evaluation_id}",
    response_model=EvaluationDetailResponse,
    responses=_COMMON_ERRORS,
)
def get_evaluation_endpoint(
    evaluation_id: str,
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> EvaluationDetailResponse:
    """Retrieve API-safe model evaluation details, metrics summary, insights & reuse warnings."""
    return service.get_evaluation(evaluation_id)


@router.get(
    "/api/evaluations/{evaluation_id}/status",
    response_model=EvaluationStatusResponse,
    responses=_COMMON_ERRORS,
)
def get_evaluation_status_endpoint(
    evaluation_id: str,
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> EvaluationStatusResponse:
    """Poll genuine execution status for a model evaluation."""
    return service.get_status(evaluation_id)


@router.get(
    "/api/evaluations/{evaluation_id}/metrics",
    responses=_COMMON_ERRORS,
)
def get_evaluation_metrics_endpoint(
    evaluation_id: str,
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> dict[str, Any]:
    """Retrieve detailed classification report or comprehensive regression metrics."""
    return service.get_metrics(evaluation_id)


@router.get(
    "/api/evaluations/{evaluation_id}/diagnostics",
    responses=_COMMON_ERRORS,
)
def get_evaluation_diagnostics_endpoint(
    evaluation_id: str,
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> dict[str, Any]:
    """Retrieve full bounded evaluation diagnostics, uncertainty, baseline & generalization."""
    return service.get_diagnostics(evaluation_id)


@router.get(
    "/api/evaluations/{evaluation_id}/confusion-matrix",
    responses=_COMMON_ERRORS,
)
def get_confusion_matrix_endpoint(
    evaluation_id: str,
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> dict[str, Any]:
    """Retrieve classification confusion matrices (raw, true, pred, all normalizations)."""
    return service.get_diagnostics(
        evaluation_id, section="confusion_matrix", require_task_family="classification"
    )


@router.get(
    "/api/evaluations/{evaluation_id}/roc",
    responses=_COMMON_ERRORS,
)
def get_roc_endpoint(
    evaluation_id: str,
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> dict[str, Any]:
    """Retrieve binary or multiclass OvR ROC curves and AUC."""
    return service.get_diagnostics(
        evaluation_id, section="roc", require_task_family="classification"
    )


@router.get(
    "/api/evaluations/{evaluation_id}/precision-recall",
    responses=_COMMON_ERRORS,
)
def get_precision_recall_endpoint(
    evaluation_id: str,
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> dict[str, Any]:
    """Retrieve binary or multiclass OvR Precision-Recall curves and Average Precision."""
    return service.get_diagnostics(
        evaluation_id, section="precision_recall", require_task_family="classification"
    )


@router.get(
    "/api/evaluations/{evaluation_id}/calibration",
    responses=_COMMON_ERRORS,
)
def get_calibration_endpoint(
    evaluation_id: str,
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> dict[str, Any]:
    """Retrieve probability calibration reliability curves, Brier score & log loss."""
    return service.get_diagnostics(
        evaluation_id, section="calibration", require_task_family="classification"
    )


@router.get(
    "/api/evaluations/{evaluation_id}/threshold-analysis",
    responses=_COMMON_ERRORS,
)
def get_threshold_analysis_endpoint(
    evaluation_id: str,
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> dict[str, Any]:
    """Retrieve binary classification threshold trade-offs (selection disabled on held-out test)."""
    return service.get_diagnostics(
        evaluation_id, section="threshold_analysis", require_task_family="classification"
    )


@router.get(
    "/api/evaluations/{evaluation_id}/errors",
    responses=_COMMON_ERRORS,
)
def get_classification_errors_endpoint(
    evaluation_id: str,
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> dict[str, Any]:
    """Retrieve bounded classification error and misclassification diagnostics."""
    return service.get_diagnostics(
        evaluation_id, section="errors", require_task_family="classification"
    )


@router.get(
    "/api/evaluations/{evaluation_id}/residuals",
    responses=_COMMON_ERRORS,
)
def get_regression_residuals_endpoint(
    evaluation_id: str,
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> dict[str, Any]:
    """Retrieve comprehensive & advanced regression residual diagnostics."""
    return service.get_diagnostics(
        evaluation_id, section="residuals", require_task_family="regression"
    )


@router.post(
    "/api/evaluations/{evaluation_id}/cancel",
    response_model=EvaluationCancelResponse,
    responses=_COMMON_ERRORS,
)
def cancel_evaluation_endpoint(
    evaluation_id: str,
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> EvaluationCancelResponse:
    """Safely request cancellation of an active evaluation."""
    return service.cancel_evaluation(evaluation_id)


@router.get(
    "/api/evaluations/{evaluation_id}/report",
    responses=_COMMON_ERRORS,
)
def download_evaluation_report_endpoint(
    evaluation_id: str,
    report_format: Annotated[str, Query(alias="format")] = "json",
    service: EvaluationService = Depends(_get_evaluation_service),  # noqa: B008
) -> Response:
    """Download evaluation report in JSON, formula-safe CSV, escaped HTML, or Markdown."""
    content, media_type, filename = service.generate_report(
        evaluation_id, report_format=report_format
    )
    headers = {
        "Content-Disposition": f'attachment; filename="{filename}"',
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "no-store",
    }
    if media_type.startswith("text/html"):
        headers["Content-Security-Policy"] = (
            "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
        )
    return Response(
        content=content,
        media_type=media_type,
        headers=headers,
    )
