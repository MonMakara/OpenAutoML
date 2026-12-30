"""Downloadable JSON and formula-safe CSV exploratory analysis report builders."""

import csv
from datetime import UTC, datetime
import io
import json
import re
from typing import Any

import pandas as pd

from app.ml_engine.dataset_analyzer import analyze_dataset
from app.ml_engine.eda.common import EDAParameterError
from app.ml_engine.eda.correlation import (
    DEFAULT_CORRELATION_THRESHOLD,
    compute_correlation_analysis,
)
from app.ml_engine.eda.descriptive import compute_column_descriptive
from app.ml_engine.eda.insights import compute_statistical_insights
from app.ml_engine.eda.missing_values import compute_missing_value_analysis
from app.ml_engine.eda.outliers import (
    DEFAULT_IQR_MULTIPLIER,
    DEFAULT_Z_THRESHOLD,
    compute_outlier_analysis,
)
from app.ml_engine.eda.target import compute_target_exploration

SUPPORTED_EXPORT_FORMATS = frozenset({"json", "csv"})
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")
_SAFE_SLUG_PATTERN = re.compile(r"[^a-zA-Z0-9_-]+")


def sanitize_csv_cell(value: Any) -> str:
    """Neutralize potential spreadsheet formula injection in exported CSV text cells."""
    if value is None:
        return ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    text = str(value)
    if text and (text[0] in _FORMULA_PREFIXES or text.lstrip().startswith(_FORMULA_PREFIXES)):
        return f"'{text}"
    return text


def build_safe_export_filename(display_name: str, export_format: str) -> str:
    """Produce a safe ASCII download filename from dataset display_name."""
    if export_format not in SUPPORTED_EXPORT_FORMATS:
        raise EDAParameterError(f"Unsupported export format '{export_format}'.")
    slug = _SAFE_SLUG_PATTERN.sub("-", (display_name or "dataset").strip()).strip("-_")[:60]
    if not slug:
        slug = "dataset"
    suffix = "eda-report.json" if export_format == "json" else "eda-summary.csv"
    return f"{slug}-{suffix}"


def _assemble_report_payload(
    df: pd.DataFrame,
    *,
    dataset_id: str,
    display_name: str,
    file_format: str,
    file_size_bytes: int,
    target_column: str | None = None,
    correlation_method: str = "pearson",
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    iqr_multiplier: float = DEFAULT_IQR_MULTIPLIER,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
) -> dict[str, Any]:
    base = analyze_dataset(df)
    descriptive = [compute_column_descriptive(df, col["name"]) for col in base["columns"]]
    missing = compute_missing_value_analysis(df, max_matrix_rows=10, max_patterns=20)
    correlation = compute_correlation_analysis(
        df, method=correlation_method, threshold=correlation_threshold
    )
    outliers = compute_outlier_analysis(
        df, method="both", iqr_multiplier=iqr_multiplier, z_threshold=z_threshold
    )
    insights = compute_statistical_insights(
        df,
        target_column=target_column,
        correlation_threshold=correlation_threshold,
    )
    target_report = (
        compute_target_exploration(df, target_column) if target_column is not None else None
    )

    return {
        "report_type": "openautoml_eda_summary",
        "generated_at": datetime.now(UTC).isoformat(),
        "raw_data_excluded": True,
        "dataset": {
            "id": dataset_id,
            "display_name": display_name,
            "file_format": file_format,
            "file_size_bytes": file_size_bytes,
            "row_count": base["row_count"],
            "column_count": base["column_count"],
            "duplicate_row_count": base["duplicate_row_count"],
            "duplicate_row_percentage": base["duplicate_row_percentage"],
        },
        "parameters": {
            "correlation_method": correlation_method,
            "correlation_threshold": correlation_threshold,
            "iqr_multiplier": iqr_multiplier,
            "z_threshold": z_threshold,
            "target_column": target_column,
        },
        "sampling_disclosure": {
            "descriptive_statistics": "exact",
            "missing_value_counts": "exact",
            "correlation_matrix": correlation["sampling"]["method"],
            "outlier_counts": "exact",
        },
        "descriptive_statistics": descriptive,
        "missing_values": {
            "summary": missing["summary"],
            "columns": missing["columns"],
            "patterns": missing["patterns"],
            "conventions": missing["conventions"],
        },
        "correlation": {
            "method": correlation["method"],
            "columns": correlation["columns"],
            "matrix": correlation["matrix"],
            "high_correlations": correlation["high_correlations"],
            "note": correlation["note"],
        },
        "outliers": {
            "parameters": outliers["parameters"],
            "columns": [
                {
                    "column": c["column"],
                    "valid_finite_count": c["valid_finite_count"],
                    "iqr_outlier_count": c["iqr"]["outlier_count"] if c.get("iqr") else None,
                    "iqr_outlier_percentage": c["iqr"]["outlier_percentage"]
                    if c.get("iqr")
                    else None,
                    "zscore_outlier_count": c["zscore"]["outlier_count"]
                    if c.get("zscore")
                    else None,
                    "zscore_outlier_percentage": c["zscore"]["outlier_percentage"]
                    if c.get("zscore")
                    else None,
                }
                for c in outliers["columns"]
            ],
            "limitations": outliers["limitations"],
        },
        "target_exploration": target_report,
        "insights": insights,
    }


def build_eda_export(
    df: pd.DataFrame,
    *,
    export_format: str,
    dataset_id: str,
    display_name: str,
    file_format: str,
    file_size_bytes: int,
    target_column: str | None = None,
    correlation_method: str = "pearson",
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    iqr_multiplier: float = DEFAULT_IQR_MULTIPLIER,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
) -> tuple[bytes, str, str]:
    """Return `(content_bytes, media_type, safe_filename)` for JSON or CSV EDA export."""
    if export_format not in SUPPORTED_EXPORT_FORMATS:
        raise EDAParameterError(
            f"Unsupported export format '{export_format}'. Choose 'json' or 'csv'."
        )

    payload = _assemble_report_payload(
        df,
        dataset_id=dataset_id,
        display_name=display_name,
        file_format=file_format,
        file_size_bytes=file_size_bytes,
        target_column=target_column,
        correlation_method=correlation_method,
        correlation_threshold=correlation_threshold,
        iqr_multiplier=iqr_multiplier,
        z_threshold=z_threshold,
    )
    filename = build_safe_export_filename(display_name, export_format)

    if export_format == "json":
        encoded = json.dumps(payload, indent=2, allow_nan=False).encode()
        return encoded, "application/json; charset=utf-8", filename

    # CSV statistical summary: strictly aggregate statistics, zero raw rows, formula-neutralized.
    outlier_by_col = {c["column"]: c for c in payload["outliers"]["columns"]}
    missing_by_col = {c["name"]: c for c in payload["missing_values"]["columns"]}

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "dataset_id",
            "dataset_display_name",
            "generated_at",
            "row_count",
            "column_count",
            "column_name",
            "detected_type",
            "valid_count",
            "missing_count",
            "missing_percentage",
            "unique_count",
            "mean",
            "median",
            "std",
            "min",
            "q1",
            "q3",
            "max",
            "iqr",
            "skewness",
            "excess_kurtosis",
            "iqr_outlier_count",
            "zscore_outlier_count",
            "most_frequent_value",
        ]
    )

    ds = payload["dataset"]
    for desc in payload["descriptive_statistics"]:
        col = desc["column"]
        stats = desc.get("statistics") or {}
        miss = missing_by_col.get(col) or {}
        out = outlier_by_col.get(col) or {}
        row = [
            ds["id"],
            ds["display_name"],
            payload["generated_at"],
            ds["row_count"],
            ds["column_count"],
            col,
            desc["detected_type"],
            stats.get("valid_count"),
            miss.get("missing_count", stats.get("missing_count")),
            miss.get("missing_percentage", stats.get("missing_percentage")),
            stats.get("unique_count"),
            stats.get("mean"),
            stats.get("median"),
            stats.get("std"),
            stats.get("min"),
            stats.get("q1"),
            stats.get("q3"),
            stats.get("max"),
            stats.get("iqr"),
            stats.get("skewness"),
            stats.get("excess_kurtosis"),
            out.get("iqr_outlier_count"),
            out.get("zscore_outlier_count"),
            stats.get("most_frequent_value"),
        ]
        writer.writerow([sanitize_csv_cell(v) for v in row])

    return buffer.getvalue().encode(), "text/csv; charset=utf-8", filename
