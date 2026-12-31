"""Step 1 architecture & boundary tests for unified background execution (AML-110)."""

import ast
from pathlib import Path

from app.jobs import (
    JobDependencyError,
    JobError,
    JobOwnershipError,
    JobStateTransitionError,
    SchedulerLeaseError,
)

JOBS_DIR = Path(__file__).resolve().parents[1] / "app" / "jobs"
FORBIDDEN_WEB_IMPORTS = frozenset({"fastapi", "starlette"})


def test_jobs_package_is_web_framework_agnostic() -> None:
    """Ensure app/jobs never imports FastAPI or Starlette."""
    py_files = sorted(JOBS_DIR.rglob("*.py"))
    assert len(py_files) >= 2
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in FORBIDDEN_WEB_IMPORTS
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in FORBIDDEN_WEB_IMPORTS


def test_jobs_exception_hierarchy() -> None:
    """Verify domain exception hierarchy inherits cleanly from JobError."""
    for exc_cls in (
        JobStateTransitionError,
        JobOwnershipError,
        JobDependencyError,
        SchedulerLeaseError,
    ):
        assert issubclass(exc_cls, JobError)
