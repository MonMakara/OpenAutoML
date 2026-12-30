"""Explicit domain exceptions for the hyperparameter optimization engine."""

from app.ml_engine.training.exceptions import TrainingError


class OptimizationError(TrainingError):
    """Base exception for all hyperparameter optimization failures."""


class SearchSpaceError(OptimizationError):
    """Raised when a hyperparameter search space or conditional rule is invalid."""


class OptimizationConfigError(OptimizationError):
    """Raised when an optimization configuration violates schema, range, or compatibility rules."""


class BudgetExceededError(OptimizationError):
    """Raised when a hard optimization resource or combination budget is exceeded."""


class OptunaUnavailableError(OptimizationError):
    """Raised when Optuna optimization is requested but optional `optuna` is not installed."""
