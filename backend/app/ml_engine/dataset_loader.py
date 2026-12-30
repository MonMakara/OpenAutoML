"""Dataset loading and preview utilities for CSV and Excel (.xlsx) files."""

from datetime import date, datetime, time
from decimal import Decimal
import math
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import BadZipFile, ZipFile, is_zipfile

import numpy as np
import pandas as pd

from app.core.config import (
    ALLOWED_DATASET_EXTENSIONS,
    MAX_DATASET_COLUMNS,
    MAX_DATASET_ROWS,
    MAX_UPLOAD_SIZE_BYTES,
    MAX_XLSX_COMPRESSION_RATIO,
    MAX_XLSX_UNCOMPRESSED_BYTES,
    MAX_XLSX_ZIP_MEMBERS,
)
from app.ml_engine.exceptions import (
    DatasetError,
    DatasetLimitExceededError,
    DatasetParseError,
    DatasetTooLargeError,
    EmptyDatasetError,
    UnsafeDatasetError,
    UnsupportedFileTypeError,
)

# Only check compression ratio once uncompressed content exceeds 1 MiB to avoid
# false positives on tiny legitimate spreadsheets containing repetitive XML.
_RATIO_CHECK_THRESHOLD_BYTES = 1 * 1024 * 1024
_CSV_SNIFF_BYTES = 8192


def validate_dataset_path(
    file_path: str | Path,
    max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
) -> Path:
    """Validate that a dataset file exists, has a supported extension, and fits size limits.

    Args:
        file_path: Path to a local CSV or XLSX dataset file.
        max_size_bytes: Maximum allowed file size in bytes.

    Returns:
        Validated Path object pointing to the dataset file.

    Raises:
        FileNotFoundError: If the file does not exist.
        DatasetError: If the path is not a regular file.
        UnsupportedFileTypeError: If the extension is not .csv or .xlsx.
        EmptyDatasetError: If the file is 0 bytes.
        DatasetTooLargeError: If the file exceeds max_size_bytes.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if not path.is_file():
        raise DatasetError(f"Dataset path is not a file: {path}")

    extension = path.suffix.lower()
    if extension not in ALLOWED_DATASET_EXTENSIONS:
        supported = ", ".join(sorted(ALLOWED_DATASET_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file format '{extension}'. Supported formats: {supported}."
        )

    file_size = path.stat().st_size
    if file_size == 0:
        raise EmptyDatasetError("Dataset file is empty.")

    if file_size > max_size_bytes:
        raise DatasetTooLargeError(
            f"Dataset file size ({file_size} bytes) exceeds the limit of {max_size_bytes} bytes."
        )

    return path


def _validate_csv_structure(path: Path) -> None:
    """Reject disguised binary files containing NUL bytes before CSV parsing."""
    with path.open("rb") as handle:
        sample = handle.read(_CSV_SNIFF_BYTES)

    if b"\x00" in sample:
        raise DatasetParseError("CSV file appears to contain binary data (NUL bytes detected).")


def _validate_xlsx_archive(
    path: Path,
    max_uncompressed_bytes: int = MAX_XLSX_UNCOMPRESSED_BYTES,
    max_members: int = MAX_XLSX_ZIP_MEMBERS,
    max_compression_ratio: float = MAX_XLSX_COMPRESSION_RATIO,
) -> None:
    """Inspect an XLSX ZIP archive for corruption, zip-slip entries, and zip bombs."""
    if not is_zipfile(path):
        raise DatasetParseError("XLSX file is not a valid ZIP-based Excel archive.")

    compressed_size = max(path.stat().st_size, 1)

    try:
        with ZipFile(path, "r") as archive:
            members = archive.infolist()
            if len(members) == 0:
                raise EmptyDatasetError("XLSX archive contains no entries.")

            if len(members) > max_members:
                raise DatasetLimitExceededError(
                    f"XLSX archive has {len(members)} entries, exceeding the limit of {max_members}."
                )

            total_uncompressed = 0
            for info in members:
                member_name = info.filename.replace("\\", "/")
                posix_path = PurePosixPath(member_name)
                if posix_path.is_absolute() or ".." in posix_path.parts:
                    raise UnsafeDatasetError(
                        f"XLSX archive contains unsafe entry path: {info.filename!r}"
                    )

                total_uncompressed += max(info.file_size, 0)
                if total_uncompressed > max_uncompressed_bytes:
                    raise DatasetLimitExceededError(
                        "XLSX uncompressed size exceeds the configured safety limit."
                    )

            if total_uncompressed > _RATIO_CHECK_THRESHOLD_BYTES:
                ratio = total_uncompressed / compressed_size
                if ratio > max_compression_ratio:
                    raise UnsafeDatasetError(
                        f"XLSX compression ratio ({ratio:.1f}x) exceeds safety limit "
                        f"({max_compression_ratio:.1f}x)."
                    )
    except BadZipFile as exc:
        raise DatasetParseError(f"Failed to read XLSX archive: {exc}") from exc


def _normalize_column_names(raw_columns: pd.Index) -> list[str]:
    """Strip whitespace, name blank headers, and disambiguate duplicate column names."""
    normalized: list[str] = []
    seen: dict[str, int] = {}

    for index, raw_name in enumerate(raw_columns, start=1):
        base = str(raw_name).strip()
        if not base or base.lower() == "nan":
            base = f"unnamed_{index}"

        count = seen.get(base, 0)
        if count == 0:
            candidate = base
            seen[base] = 1
        else:
            suffix = count + 1
            candidate = f"{base}_{suffix}"
            while candidate in seen:
                suffix += 1
                candidate = f"{base}_{suffix}"
            seen[base] = suffix
            seen[candidate] = 1

        normalized.append(candidate)

    return normalized


def load_dataset(
    file_path: str | Path,
    max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
    max_rows: int = MAX_DATASET_ROWS,
    max_columns: int = MAX_DATASET_COLUMNS,
    max_xlsx_uncompressed_bytes: int = MAX_XLSX_UNCOMPRESSED_BYTES,
    max_xlsx_members: int = MAX_XLSX_ZIP_MEMBERS,
    max_xlsx_compression_ratio: float = MAX_XLSX_COMPRESSION_RATIO,
) -> pd.DataFrame:
    """Load and validate a CSV or XLSX dataset file into a pandas DataFrame.

    Args:
        file_path: Path to a CSV or XLSX file.
        max_size_bytes: Maximum allowed file size in bytes.
        max_rows: Maximum permitted row count.
        max_columns: Maximum permitted column count.
        max_xlsx_uncompressed_bytes: Maximum expanded ZIP size for XLSX files.
        max_xlsx_members: Maximum number of entries in an XLSX archive.
        max_xlsx_compression_ratio: Maximum allowed uncompressed/compressed ratio.

    Returns:
        A non-empty pandas DataFrame with unique, stripped string column names.

    Raises:
        FileNotFoundError: If the file does not exist.
        UnsupportedFileTypeError: If the file extension is unsupported.
        DatasetTooLargeError: If the file is larger than max_size_bytes.
        DatasetLimitExceededError: If rows, columns, or XLSX expansion exceed limits.
        UnsafeDatasetError: If an XLSX archive contains unsafe paths or zip-bomb ratios.
        EmptyDatasetError: If the file has no rows or no columns.
        DatasetParseError: If the file cannot be parsed as CSV or XLSX.
    """
    path = validate_dataset_path(file_path, max_size_bytes=max_size_bytes)
    extension = path.suffix.lower()

    if extension == ".csv":
        _validate_csv_structure(path)
    else:
        _validate_xlsx_archive(
            path,
            max_uncompressed_bytes=max_xlsx_uncompressed_bytes,
            max_members=max_xlsx_members,
            max_compression_ratio=max_xlsx_compression_ratio,
        )

    try:
        if extension == ".csv":
            dataframe = pd.read_csv(path, nrows=max_rows + 1)
        else:
            dataframe = pd.read_excel(path, engine="openpyxl", nrows=max_rows + 1)
    except pd.errors.EmptyDataError as exc:
        raise EmptyDatasetError("Dataset file contains no data.") from exc
    except (
        pd.errors.ParserError,
        UnicodeDecodeError,
        BadZipFile,
        KeyError,
        ValueError,
        OSError,
    ) as exc:
        raise DatasetParseError(f"Failed to parse dataset file: {exc}") from exc

    if dataframe.empty or len(dataframe.columns) == 0:
        raise EmptyDatasetError("Dataset contains no rows or no columns.")

    if len(dataframe) > max_rows:
        raise DatasetLimitExceededError(
            f"Dataset exceeds the maximum allowed row count ({max_rows})."
        )

    if len(dataframe.columns) > max_columns:
        raise DatasetLimitExceededError(
            f"Dataset has {len(dataframe.columns)} columns, exceeding the limit of {max_columns}."
        )

    dataframe.columns = _normalize_column_names(dataframe.columns)
    return dataframe


def _to_json_value(value: Any) -> Any:
    """Convert pandas, NumPy, temporal, and arbitrary values into strict JSON values."""
    if value is None:
        return None
    if isinstance(value, (datetime, date, time, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        return float(value)
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, (bool, int, str)):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def get_dataset_preview(
    df: pd.DataFrame,
    num_rows: int = 10,
    offset: int = 0,
) -> dict[str, Any]:
    """Return up to `num_rows` starting at `offset` as a strict JSON-ready dictionary.

    Args:
        df: Loaded pandas DataFrame.
        num_rows: Number of rows to include in the preview (must be >= 1).
        offset: Zero-based starting row index (must be >= 0).

    Returns:
        Dictionary containing columns, preview rows, total row count, and preview row count.
    """
    if num_rows < 1:
        raise ValueError("num_rows must be at least 1.")
    if offset < 0:
        raise ValueError("offset must be non-negative.")

    sample = df.iloc[offset : offset + num_rows]
    columns = [str(col) for col in df.columns]
    rows = [
        {columns[col_idx]: _to_json_value(cell) for col_idx, cell in enumerate(row)}
        for row in sample.itertuples(index=False, name=None)
    ]

    return {
        "columns": columns,
        "rows": rows,
        "total_rows": int(len(df)),
        "preview_rows": len(rows),
    }
