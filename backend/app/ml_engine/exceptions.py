"""Custom exceptions raised by the OpenAutoML dataset and ML modules."""


class DatasetError(Exception):
    """Base exception for dataset validation, loading, and analysis errors."""


class UnsupportedFileTypeError(DatasetError):
    """Raised when a dataset file does not have a supported extension."""


class DatasetTooLargeError(DatasetError):
    """Raised when a dataset file exceeds the configured maximum size."""


class DatasetLimitExceededError(DatasetError):
    """Raised when dataset dimensions or archive expansion exceed safety limits."""


class UnsafeDatasetError(DatasetError):
    """Raised when a dataset file exhibits unsafe archive or structural patterns."""


class EmptyDatasetError(DatasetError):
    """Raised when a dataset file or DataFrame contains no rows or columns."""


class DatasetParseError(DatasetError):
    """Raised when a CSV or Excel file cannot be parsed into a DataFrame."""
