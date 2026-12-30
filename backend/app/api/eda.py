"""Exploratory Data Analysis (EDA) REST API routes (Milestone 3 / AML-030)."""

from fastapi import APIRouter, Depends, Request, Response

from app.api.dependencies import get_dataset_access_service
from app.schemas import ErrorResponse
from app.schemas.eda import (
    BivariateRequest,
    CorrelationRequest,
    EdaEnvelopeResponse,
    EdaExportRequest,
    EdaOverviewResponse,
    InsightsRequest,
    MissingValuesRequest,
    OutliersRequest,
    TargetExplorationRequest,
    UnivariateRequest,
)
from app.services.dataset_access import DatasetAccessService
from app.services.eda_service import EDACache, EDAService

router = APIRouter(prefix="/api/datasets", tags=["eda"])

_COMMON_ERRORS = {
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    500: {"model": ErrorResponse},
}


def _get_eda_cache(request: Request) -> EDACache:
    cache = getattr(request.app.state, "eda_cache", None)
    if cache is None:
        cache = EDACache()
        request.app.state.eda_cache = cache
    return cache


def _get_eda_service(
    access_service: DatasetAccessService = Depends(get_dataset_access_service),  # noqa: B008
    eda_cache: EDACache = Depends(_get_eda_cache),  # noqa: B008
) -> EDAService:
    return EDAService(access_service=access_service, eda_cache=eda_cache)


@router.get(
    "/{dataset_id}/eda/overview",
    response_model=EdaOverviewResponse,
    responses=_COMMON_ERRORS,
)
def get_eda_overview_endpoint(
    dataset_id: str,
    service: EDAService = Depends(_get_eda_service),  # noqa: B008
) -> EdaOverviewResponse:
    """Return extended EDA overview, column catalog, descriptive stats, and resource limits."""
    return service.get_overview(dataset_id)


@router.post(
    "/{dataset_id}/eda/univariate",
    response_model=EdaEnvelopeResponse,
    responses=_COMMON_ERRORS,
)
def post_eda_univariate_endpoint(
    dataset_id: str,
    payload: UnivariateRequest,
    service: EDAService = Depends(_get_eda_service),  # noqa: B008
) -> EdaEnvelopeResponse:
    """Compute visualization-ready univariate analysis for a single dataset column."""
    return service.run_univariate(dataset_id, payload)


@router.post(
    "/{dataset_id}/eda/bivariate",
    response_model=EdaEnvelopeResponse,
    responses=_COMMON_ERRORS,
)
def post_eda_bivariate_endpoint(
    dataset_id: str,
    payload: BivariateRequest,
    service: EDAService = Depends(_get_eda_service),  # noqa: B008
) -> EdaEnvelopeResponse:
    """Compute visualization-ready bivariate analysis between two compatible columns."""
    return service.run_bivariate(dataset_id, payload)


@router.post(
    "/{dataset_id}/eda/correlation",
    response_model=EdaEnvelopeResponse,
    responses=_COMMON_ERRORS,
)
def post_eda_correlation_endpoint(
    dataset_id: str,
    payload: CorrelationRequest | None = None,
    service: EDAService = Depends(_get_eda_service),  # noqa: B008
) -> EdaEnvelopeResponse:
    """Compute Pearson or Spearman correlation matrix and high-correlation pairs."""
    return service.run_correlation(dataset_id, payload or CorrelationRequest())


@router.post(
    "/{dataset_id}/eda/missing-values",
    response_model=EdaEnvelopeResponse,
    responses=_COMMON_ERRORS,
)
def post_eda_missing_values_endpoint(
    dataset_id: str,
    payload: MissingValuesRequest | None = None,
    service: EDAService = Depends(_get_eda_service),  # noqa: B008
) -> EdaEnvelopeResponse:
    """Compute missing value counts, co-occurrence patterns, and sampled missingness matrix."""
    return service.run_missing_values(dataset_id, payload or MissingValuesRequest())


@router.post(
    "/{dataset_id}/eda/outliers",
    response_model=EdaEnvelopeResponse,
    responses=_COMMON_ERRORS,
)
def post_eda_outliers_endpoint(
    dataset_id: str,
    payload: OutliersRequest | None = None,
    service: EDAService = Depends(_get_eda_service),  # noqa: B008
) -> EdaEnvelopeResponse:
    """Compute IQR and/or Z-score statistical outlier candidates for numerical columns."""
    return service.run_outliers(dataset_id, payload or OutliersRequest())


@router.post(
    "/{dataset_id}/eda/target",
    response_model=EdaEnvelopeResponse,
    responses=_COMMON_ERRORS,
)
def post_eda_target_endpoint(
    dataset_id: str,
    payload: TargetExplorationRequest,
    service: EDAService = Depends(_get_eda_service),  # noqa: B008
) -> EdaEnvelopeResponse:
    """Explore a candidate target column (read-only suggestion, no training or resampling)."""
    return service.run_target_exploration(dataset_id, payload)


@router.post(
    "/{dataset_id}/eda/insights",
    response_model=EdaEnvelopeResponse,
    responses=_COMMON_ERRORS,
)
def post_eda_insights_endpoint(
    dataset_id: str,
    payload: InsightsRequest | None = None,
    service: EDAService = Depends(_get_eda_service),  # noqa: B008
) -> EdaEnvelopeResponse:
    """Generate deterministic rule-based statistical insights for the dataset."""
    return service.run_insights(dataset_id, payload or InsightsRequest())


@router.post(
    "/{dataset_id}/eda/export",
    responses=_COMMON_ERRORS,
)
def post_eda_export_endpoint(
    dataset_id: str,
    payload: EdaExportRequest | None = None,
    service: EDAService = Depends(_get_eda_service),  # noqa: B008
) -> Response:
    """Download a JSON analysis report or formula-safe CSV statistical summary."""
    content, media_type, filename = service.export_report(dataset_id, payload or EdaExportRequest())
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )
