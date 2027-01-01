"""Architecture & AST purity boundary tests for Milestone 13 app.inference (Step 1)."""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_MODULES = frozenset({"fastapi", "starlette", "subprocess", "pickle"})
FORBIDDEN_CALLS = frozenset({"eval", "exec", "__import__"})


def test_inference_package_respects_pure_domain_boundaries() -> None:
    inference_dir = Path(__file__).resolve().parents[1] / "app" / "inference"
    py_files = sorted(inference_dir.glob("*.py"))
    assert len(py_files) >= 2

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in FORBIDDEN_MODULES, (
                        f"{py_file.name} imports forbidden module '{root}'"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in FORBIDDEN_MODULES, (
                    f"{py_file.name} imports from forbidden module '{root}'"
                )
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in FORBIDDEN_CALLS, (
                    f"{py_file.name} calls forbidden builtin '{node.func.id}'"
                )


def test_adr_016_and_progress_record_exist() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    assert (
        repo_root / "docs" / "decisions" / "ADR-016-model-inference-and-export-architecture.md"
    ).is_file()
    assert (repo_root / "docs" / "project" / "milestones" / "M13_PROGRESS.md").is_file()
