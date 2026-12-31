"""Step 1: Architecture & AST isolation tests for `ml_engine/explainability`."""

import ast
from pathlib import Path

EXPLAINABILITY_DIR = Path(__file__).resolve().parent.parent / "app" / "ml_engine" / "explainability"
FORBIDDEN_MODULES = frozenset(
    {"fastapi", "starlette", "sqlalchemy", "alembic", "pickle", "joblib", "subprocess"}
)
FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "__import__"})


def test_explainability_package_exists_and_exports_core_symbols() -> None:
    from app.ml_engine.explainability import (
        XAI_SCHEMA_VERSION,
        ExplanationMethodId,
        ExplanationOutputSpace,
        ExplanationScope,
    )

    assert XAI_SCHEMA_VERSION == "1.0"
    assert ExplanationMethodId.PERMUTATION_IMPORTANCE.value == "permutation_importance"
    assert ExplanationOutputSpace.PROBABILITY.value == "probability"
    assert ExplanationScope.GLOBAL.value == "global"


def test_explainability_modules_are_framework_and_pickle_free() -> None:
    py_files = sorted(EXPLAINABILITY_DIR.rglob("*.py"))
    assert len(py_files) >= 3
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod not in FORBIDDEN_MODULES, (
                        f"Forbidden import '{alias.name}' in {path.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                assert root_mod not in FORBIDDEN_MODULES, (
                    f"Forbidden import-from '{node.module}' in {path.name}"
                )
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in FORBIDDEN_CALLS, (
                    f"Forbidden call '{node.func.id}' in {path.name}"
                )
