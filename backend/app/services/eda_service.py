"""Application service orchestrating read-only Exploratory Data Analysis operations."""

from collections import OrderedDict
from datetime import UTC, datetime
import json
from threading import Lock
from typing import Any

from app.ml_engine.dataset_analyzer import analyze_dataset
from app.ml_engine.eda import (
    MAX_CORRELATION_COLUMNS,
    MAX_GROUPS,
    MAX_HISTOGRAM_BINS,
    MAX_MISSING_MATRIX_COLUMNS,
    MAX_MISSING_MATRIX_ROWS,
    MAX_SCATTER_POINTS,
    MAX_TOP_CATEGORIES,
    EDAColumnNotFoundError,
    EDACompatibilityError,
    EDAParameterError,
    build_eda_export,
    compute_bivariate_analysis,
    compute_column_descriptive,
    compute_correlation_analysis,
    compute_missing_value_analysis,
    compute_outlier_analysis,
    compute_statistical_insights,
    compute_target_exploration,
    compute_univariate_analysis,
)
from app.schemas.eda import (
    BivariateRequest,
    CorrelationRequest,
    EdaColumnCatalogItem,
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
from app.services.exceptions import DatasetValidationError

DEFAULT_EDA_CACHE_MAX_ENTRIES = 128


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _eda_limits() -> dict[str, int]:
    return {
        "max_histogram_bins": MAX_HISTOGRAM_BINS,
        "max_top_categories": MAX_TOP_CATEGORIES,
        "max_groups": MAX_GROUPS,
        "max_scatter_points": MAX_SCATTER_POINTS,
        "max_correlation_columns": MAX_CORRELATION_COLUMNS,
        "max_missing_matrix_rows": MAX_MISSING_MATRIX_ROWS,
        "max_missing_matrix_columns": MAX_MISSING_MATRIX_COLUMNS,
    }


class EDACache:
    """Thread-safe bounded LRU cache for read-only EDA results.

    Entries are keyed by `(dataset_id, sha256_checksum, file_size_bytes, storage_key,
    operation, canonical_params)`. Every lookup runs AFTER verifying live dataset
    existence and `ready` state in `DatasetAccessService`, so deleted or modified
    datasets can never serve stale cached results.
    """

    def __init__(self, max_entries: int = DEFAULT_EDA_CACHE_MAX_ENTRIES) -> None:
        self._max_entries = max(1, max_entries)
        self._entries: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._lock = Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[Any, ...]) -> Any | None:
        with self._lock:
            if key not in self._entries:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return self._entries[key]

    def set(self, key: tuple[Any, ...], value: Any) -> None:
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


class EDAService:
    """Read-only EDA orchestrator reusing shared dataset access and pure ml_engine.eda."""

    def __init__(
        self,
        access_service: DatasetAccessService,
        eda_cache: EDACache | None = None,
    ) -> None:
        self._access = access_service
        self._cache = eda_cache

    def _run_safe(self, func: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return func(*args, **kwargs)
        except (EDAColumnNotFoundError, EDACompatibilityError, EDAParameterError) as exc:
            raise DatasetValidationError(str(exc)) from exc

    def _build_cache_key(
        self,
        record: Any,
        operation: str,
        params: dict[str, Any] | None = None,
    ) -> tuple[Any, ...]:
        canonical = json.dumps(params or {}, sort_keys=True, separators=(",", ":"))
        return (
            record.id,
            record.sha256_checksum,
            record.file_size_bytes,
            record.storage_key,
            operation,
            canonical,
        )

    def _execute_cached(
        self,
        dataset_id: str,
        operation: str,
        params: dict[str, Any],
        compute_fn: Any,
    ) -> EdaEnvelopeResponse:
        # Always verify live DB record + ready state + backing file existence first.
        record, _ = self._access.get_ready_dataset_path(dataset_id)
        cache_key = self._build_cache_key(record, operation, params)

        if self._cache is not None:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return EdaEnvelopeResponse(
                    dataset_id=record.id,
                    display_name=record.display_name,
                    analyzed_at=_utc_now_iso(),
                    result=cached,
                )

        record, df = self._access.load_ready_dataframe(dataset_id)
        result = self._run_safe(compute_fn, df)
        if self._cache is not None:
            self._cache.set(cache_key, result)

        return EdaEnvelopeResponse(
            dataset_id=record.id,
            display_name=record.display_name,
            analyzed_at=_utc_now_iso(),
            result=result,
        )

    def get_overview(self, dataset_id: str) -> EdaOverviewResponse:
        record, _ = self._access.get_ready_dataset_path(dataset_id)
        cache_key = self._build_cache_key(record, "overview")
        if self._cache is not None:
            cached_payload = self._cache.get(cache_key)
            if cached_payload is not None:
                return EdaOverviewResponse(
                    dataset_id=record.id,
                    display_name=record.display_name,
                    file_format=record.file_format,
                    file_size_bytes=record.file_size_bytes,
                    analyzed_at=_utc_now_iso(),
                    **cached_payload,
                )

        record, df = self._access.load_ready_dataframe(dataset_id)
        base_analysis = analyze_dataset(df)

        columns_catalog: list[EdaColumnCatalogItem] = []
        descriptive_stats: list[dict[str, Any]] = []
        type_counts: dict[str, int] = {}

        for col_meta in base_analysis["columns"]:
            col_name = col_meta["name"]
            detected_type = col_meta["detected_type"]
            type_counts[detected_type] = type_counts.get(detected_type, 0) + 1
            columns_catalog.append(
                EdaColumnCatalogItem(
                    name=col_name,
                    dtype=col_meta["dtype"],
                    detected_type=detected_type,
                    has_mixed_types=col_meta["has_mixed_types"],
                    missing_count=col_meta["missing_count"],
                    missing_percentage=col_meta["missing_percentage"],
                    unique_count=col_meta["unique_count"],
                    is_constant=col_meta["is_constant"],
                )
            )
            descriptive_stats.append(compute_column_descriptive(df, col_name))

        overview_payload = {
            "row_count": base_analysis["row_count"],
            "column_count": base_analysis["column_count"],
            "duplicate_row_count": base_analysis["duplicate_row_count"],
            "duplicate_row_percentage": base_analysis["duplicate_row_percentage"],
            "total_missing_cells": base_analysis["total_missing_values"],
            "total_missing_percentage": base_analysis["total_missing_percentage"],
            "type_counts": type_counts,
            "columns": columns_catalog,
            "descriptive_statistics": descriptive_stats,
            "limits": _eda_limits(),
            "methodology_notes": list(base_analysis["methodology_notes"]),
        }
        if self._cache is not None:
            self._cache.set(cache_key, overview_payload)

        return EdaOverviewResponse(
            dataset_id=record.id,
            display_name=record.display_name,
            file_format=record.file_format,
            file_size_bytes=record.file_size_bytes,
            analyzed_at=_utc_now_iso(),
            **overview_payload,
        )

    def run_univariate(self, dataset_id: str, payload: UnivariateRequest) -> EdaEnvelopeResponse:
        return self._execute_cached(
            dataset_id,
            "univariate",
            payload.model_dump(),
            lambda df: compute_univariate_analysis(
                df,
                payload.column,
                bins=payload.bins,
                top_n=payload.top_n,
                time_interval=payload.time_interval,
                percentiles=payload.percentiles,
            ),
        )

    def run_bivariate(self, dataset_id: str, payload: BivariateRequest) -> EdaEnvelopeResponse:
        return self._execute_cached(
            dataset_id,
            "bivariate",
            payload.model_dump(),
            lambda df: compute_bivariate_analysis(
                df,
                payload.x_column,
                payload.y_column,
                max_points=payload.max_points,
                max_groups=payload.max_groups,
                aggregation=payload.aggregation,
                time_interval=payload.time_interval,
            ),
        )

    def run_correlation(self, dataset_id: str, payload: CorrelationRequest) -> EdaEnvelopeResponse:
        return self._execute_cached(
            dataset_id,
            "correlation",
            payload.model_dump(),
            lambda df: compute_correlation_analysis(
                df,
                method=payload.method,
                columns=payload.columns,
                threshold=payload.threshold,
                max_columns=payload.max_columns,
            ),
        )

    def run_missing_values(
        self, dataset_id: str, payload: MissingValuesRequest
    ) -> EdaEnvelopeResponse:
        return self._execute_cached(
            dataset_id,
            "missing_values",
            payload.model_dump(),
            lambda df: compute_missing_value_analysis(
                df,
                max_matrix_rows=payload.max_matrix_rows,
                max_matrix_columns=payload.max_matrix_columns,
                max_patterns=payload.max_patterns,
            ),
        )

    def run_outliers(self, dataset_id: str, payload: OutliersRequest) -> EdaEnvelopeResponse:
        return self._execute_cached(
            dataset_id,
            "outliers",
            payload.model_dump(),
            lambda df: compute_outlier_analysis(
                df,
                columns=payload.columns,
                method=payload.method,
                iqr_multiplier=payload.iqr_multiplier,
                z_threshold=payload.z_threshold,
            ),
        )

    def run_target_exploration(
        self, dataset_id: str, payload: TargetExplorationRequest
    ) -> EdaEnvelopeResponse:
        return self._execute_cached(
            dataset_id,
            "target",
            payload.model_dump(),
            lambda df: compute_target_exploration(
                df,
                payload.target_column,
                bins=payload.bins,
                top_n=payload.top_n,
            ),
        )

    def run_insights(self, dataset_id: str, payload: InsightsRequest) -> EdaEnvelopeResponse:
        return self._execute_cached(
            dataset_id,
            "insights",
            payload.model_dump(),
            lambda df: compute_statistical_insights(
                df,
                target_column=payload.target_column,
                correlation_threshold=payload.correlation_threshold,
                skewness_threshold=payload.skewness_threshold,
            ),
        )

    def export_report(self, dataset_id: str, payload: EdaExportRequest) -> tuple[bytes, str, str]:
        record, df = self._access.load_ready_dataframe(dataset_id)
        try:
            return build_eda_export(
                df,
                export_format=payload.format,
                dataset_id=record.id,
                display_name=record.display_name,
                file_format=record.file_format,
                file_size_bytes=record.file_size_bytes,
                target_column=payload.target_column,
                correlation_method=payload.correlation_method,
                correlation_threshold=payload.correlation_threshold,
                iqr_multiplier=payload.iqr_multiplier,
                z_threshold=payload.z_threshold,
            )
        except (EDAColumnNotFoundError, EDACompatibilityError, EDAParameterError) as exc:
            raise DatasetValidationError(str(exc)) from exc
