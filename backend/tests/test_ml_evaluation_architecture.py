"""Step 1 architecture boundary tests for unified evaluation package (AML-090)."""

import ast
from pathlib import Path

from app.ml_engine.evaluation import (
    DEVELOPMENT_SOURCES,
    EVALUATION_SCHEMA_VERSION,
    HELD_OUT_GOVERNANCE_NOTE,
    TERMINAL_EVALUATION_STATUSES,
    EvaluationSourceType,
    EvaluationStatus,
)

_EVAL_DIR = Path(__file__).resolve().parent.parent / "app" / "ml_engine" / "evaluation"
_FORBIDDEN_IMPORTS = {
    "fastapi",
    "starlette",
    "sqlalchemy",
    "alembic",
    "pickle",
    "joblib",
    "subprocess",
}


def test_evaluation_package_architecture_and_constants() -> None:
    assert EVALUATION_SCHEMA_VERSION == "1.0"
    assert EvaluationSourceType.HELD_OUT_TEST.value not in DEVELOPMENT_SOURCES
    assert EvaluationSourceType.TRAINING_DIAGNOSTICS.value not in DEVELOPMENT_SOURCES
    assert EvaluationSourceType.CROSS_VALIDATION.value in DEVELOPMENT_SOURCES
    assert EvaluationStatus.COMPLETED.value in TERMINAL_EVALUATION_STATUSES
    assert "optimistically biased" in HELD_OUT_GOVERNANCE_NOTE


def test_evaluation_engine_has_zero_web_db_or_serialization_imports() -> None:
    py_files = sorted(_EVAL_DIR.rglob("*.py"))
    assert len(py_files) >= 3
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in _FORBIDDEN_IMPORTS
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in _FORBIDDEN_IMPORTS
