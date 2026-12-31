"""Step 1 architectural boundary tests for backend/app/lifecycle (AML-120)."""

import ast
from pathlib import Path

from app.lifecycle import (
    ArtifactReferenceError,
    DatasetVersionError,
    ImportValidationError,
    LifecycleError,
    LifecycleNotFoundError,
    LineageError,
    ModelRegistryError,
    ReproductionError,
)


def test_lifecycle_exception_hierarchy() -> None:
    for cls in (
        LifecycleNotFoundError,
        DatasetVersionError,
        ModelRegistryError,
        LineageError,
        ReproductionError,
        ImportValidationError,
        ArtifactReferenceError,
    ):
        assert issubclass(cls, LifecycleError)


def test_lifecycle_package_remains_web_and_unsafe_call_free() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "app" / "lifecycle"
    py_files = sorted(pkg_dir.glob("*.py"))
    assert py_files

    forbidden_modules = ("fastapi", "starlette", "pickle", "joblib", "subprocess")
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_modules), (
                        f"Forbidden import '{alias.name}' in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_modules), (
                    f"Forbidden import from '{node.module}' in {py_file.name}"
                )
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"eval", "exec", "compile", "__import__"}
