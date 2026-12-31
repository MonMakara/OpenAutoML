"""Explicit domain exceptions for the Explainable AI (XAI) engine."""

from app.ml_engine.exceptions import DatasetError


class ExplainabilityError(DatasetError):
    """Base exception for explainability validation and execution errors."""


class ExplainabilityConfigError(ExplainabilityError):
    """Raised when an explanation configuration or parameter is invalid."""


class ExplainabilityCompatibilityError(ExplainabilityError):
    """Raised when a model, dataset, or feature is incompatible with an XAI method."""


class ExplainabilityDependencyError(ExplainabilityError):
    """Raised when an optional XAI dependency (e.g., shap, lime) is unavailable."""


class ExplainabilityDataError(ExplainabilityError):
    """Raised when explanation data selection or partition boundaries fail validation."""


class ExplainabilityExecutionError(ExplainabilityError):
    """Raised when an explanation computation fails safely."""
