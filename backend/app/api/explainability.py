"""Independent Explainable AI (XAI) REST API router (Phase 10A)."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, Response, status

from app.api.dependencies import get_dataset_access_service
from app.core.database import DatabaseManager
from app.core.storage import StorageService
from app.repositories.explainability_repository import DEFAULT_XAI_LIST_LIMIT, MAX_XAI_LIST_LIMIT
from app.schemas import ErrorResponse
from app.schemas.explainability import (
    ExplainabilityRunCreateRequest,
    ExplainabilityRunListResponse,
    ExplainabilityRunSummaryResponse,
    LocalExplanationRequest,
)
from app.services.dataset_access import DatasetAccessService
from app.services.explainability_service import ExplainabilityService

router = APIRouter(tags=["explainability"])

_COMMON_ERRORS = {
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    500: {"model": ErrorResponse},
}


def _get_explainability_service(
    request: Request,
    access_service: DatasetAccessService = Depends(get_dataset_access_service),  # noqa: B008
) -> ExplainabilityService:
    db_manager: DatabaseManager = request.app.state.db_manager
    storage_service: StorageService = request.app.state.storage_service
    job_manager = getattr(request.app.state, "explainability_executor", None)
    return ExplainabilityService(
        access_service=access_service,
        db_manager=db_manager,
        storage_service=storage_service,
        job_manager=job_manager,
    )


@router.get("/api/explainability/methods")
def list_explainability_methods_endpoint(
    service: ExplainabilityService = Depends(_get_explainability_service),  # noqa: B008
) -> dict[str, Any]:
    """Return authoritative explanation capability registry."""
    return service.list_methods()


@router.post(
    "/api/explainability/runs",
    response_model=ExplainabilityRunSummaryResponse,
    status_code=status.HTTP_201_CREATED,
    responses=_COMMON_ERRORS,
)
def create_explainability_run_endpoint(
    payload: ExplainabilityRunCreateRequest,
    service: ExplainabilityService = Depends(_get_explainability_service),  # noqa: B008
) -> dict[str, Any]:
    """Compute and store a bounded explanation run for a trusted model artifact."""
    return service.create_run(payload)


@router.get(
    "/api/explainability/runs",
    response_model=ExplainabilityRunListResponse,
    responses=_COMMON_ERRORS,
)
def list_explainability_runs_endpoint(
    dataset_id: Annotated[str | None, Query()] = None,
    experiment_id: Annotated[str | None, Query()] = None,
    artifact_id: Annotated[str | None, Query()] = None,
    evaluation_id: Annotated[str | None, Query()] = None,
    run_status: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_XAI_LIST_LIMIT)] = DEFAULT_XAI_LIST_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: ExplainabilityService = Depends(_get_explainability_service),  # noqa: B008
) -> dict[str, Any]:
    """List persisted explainability runs with bounded pagination and filters."""
    return service.list_runs(
        dataset_id=dataset_id,
        experiment_id=experiment_id,
        artifact_id=artifact_id,
        evaluation_id=evaluation_id,
        status=run_status,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/api/explainability/runs/{run_id}",
    response_model=ExplainabilityRunSummaryResponse,
    responses=_COMMON_ERRORS,
)
def get_explainability_run_endpoint(
    run_id: str,
    service: ExplainabilityService = Depends(_get_explainability_service),  # noqa: B008
) -> dict[str, Any]:
    """Retrieve summary metadata and insights for an explanation run."""
    return service.get_run(run_id)


@router.get("/api/explainability/runs/{run_id}/status", responses=_COMMON_ERRORS)
def get_explainability_run_status_endpoint(
    run_id: str,
    service: ExplainabilityService = Depends(_get_explainability_service),  # noqa: B008
) -> dict[str, Any]:
    """Return live status for a background explainability run."""
    return service.get_run_status(run_id)


@router.post("/api/explainability/runs/{run_id}/cancel", responses=_COMMON_ERRORS)
def cancel_explainability_run_endpoint(
    run_id: str,
    service: ExplainabilityService = Depends(_get_explainability_service),  # noqa: B008
) -> dict[str, Any]:
    """Request cancellation of an active background explainability run."""
    return service.cancel_run(run_id)


@router.get("/api/explainability/runs/{run_id}/importance", responses=_COMMON_ERRORS)
def get_explainability_importance_endpoint(
    run_id: str,
    service: ExplainabilityService = Depends(_get_explainability_service),  # noqa: B008
) -> dict[str, Any]:
    """Return native, linear coefficient, and/or permutation importance results."""
    return service.get_run_section(
        run_id, ("native_importance", "linear_coefficients", "permutation_importance")
    )


@router.get("/api/explainability/runs/{run_id}/shap", responses=_COMMON_ERRORS)
def get_explainability_shap_endpoint(
    run_id: str,
    service: ExplainabilityService = Depends(_get_explainability_service),  # noqa: B008
) -> dict[str, Any]:
    """Return global SHAP summary, beeswarm, and dependence results."""
    return service.get_run_section(run_id, ("shap",))


@router.get("/api/explainability/runs/{run_id}/partial-dependence", responses=_COMMON_ERRORS)
def get_explainability_pdp_endpoint(
    run_id: str,
    service: ExplainabilityService = Depends(_get_explainability_service),  # noqa: B008
) -> dict[str, Any]:
    """Return 1D or 2D partial dependence results."""
    return service.get_run_section(run_id, ("partial_dependence",))


@router.get("/api/explainability/runs/{run_id}/ice", responses=_COMMON_ERRORS)
def get_explainability_ice_endpoint(
    run_id: str,
    service: ExplainabilityService = Depends(_get_explainability_service),  # noqa: B008
) -> dict[str, Any]:
    """Return Individual Conditional Expectation (ICE) curves and PDP overlay."""
    return service.get_run_section(run_id, ("ice",))


@router.post("/api/explainability/local", responses=_COMMON_ERRORS)
def explain_local_prediction_endpoint(
    payload: LocalExplanationRequest,
    service: ExplainabilityService = Depends(_get_explainability_service),  # noqa: B008
) -> dict[str, Any]:
    """Generate a local explanation for a permitted dataset row or manual feature values."""
    return service.explain_local(payload)


def _build_report_headers(filename: str, media_type: str) -> dict[str, str]:
    headers = {
        "Content-Disposition": f'attachment; filename="{filename}"',
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "no-store",
    }
    if media_type.startswith("text/html"):
        headers["Content-Security-Policy"] = (
            "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
        )
    return headers


@router.get("/api/explainability/runs/{run_id}/export", responses=_COMMON_ERRORS)
def export_explainability_report_endpoint(
    run_id: str,
    report_format: str = Query(default="json", alias="format"),
    service: ExplainabilityService = Depends(_get_explainability_service),  # noqa: B008
) -> Response:
    """Export an explainability report as JSON, formula-safe CSV, HTML, or Markdown."""
    content, media_type, ext = service.export_run_report(run_id, fmt=report_format)
    safe_id = "".join(c for c in run_id if c.isalnum() or c == "-")[:16] or "report"
    headers = _build_report_headers(f"xai-report-{safe_id}.{ext}", media_type)
    return Response(content=content, media_type=media_type, headers=headers)


@router.get("/api/explainability/runs/{run_id}/combined-report", responses=_COMMON_ERRORS)
def export_combined_report_endpoint(
    run_id: str,
    report_format: str = Query(default="json", alias="format"),
    service: ExplainabilityService = Depends(_get_explainability_service),  # noqa: B008
) -> Response:
    """Export a combined Milestone 9 evaluation + Milestone 10 explainability report."""
    content, media_type, ext = service.export_combined_report(run_id, fmt=report_format)
    safe_id = "".join(c for c in run_id if c.isalnum() or c == "-")[:16] or "combined"
    headers = _build_report_headers(f"combined-report-{safe_id}.{ext}", media_type)
    return Response(content=content, media_type=media_type, headers=headers)
