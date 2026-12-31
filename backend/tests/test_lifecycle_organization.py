"""Tests for Unicode tags & sanitized notes organization tools (AML-120)."""

from pathlib import Path

import pytest

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.lifecycle.exceptions import LifecycleError
from app.lifecycle.organization import OrganizationService


def test_tags_and_notes_unicode_and_html_sanitization(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'org.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)
    svc = OrganizationService(db)

    tags = svc.add_tag("experiment", "exp-1", "Baseline-v1")
    tags = svc.add_tag("experiment", "exp-1", "日本語タグ")
    assert tags == ["baseline-v1", "日本語タグ"]

    with pytest.raises(LifecycleError):
        svc.add_tag("experiment", "exp-1", "<script>alert(1)</script>")

    note = svc.create_note(
        entity_type="experiment",
        entity_id="exp-1",
        category="limitation",
        title="Observed drift <script>bad()</script>",
        content="Use median imputation; <img src=x onerror=alert(1)> javascript:void(0) データ分析",
    )
    assert "<script>" not in note["title"]
    assert "<img" not in note["content"]
    assert "javascript:" not in note["content"]
    assert "データ分析" in note["content"]

    assert len(svc.list_notes("experiment", "exp-1")) == 1
    svc.delete_note(note["id"])
    assert svc.list_notes("experiment", "exp-1") == []

    remaining = svc.remove_tag("experiment", "exp-1", "baseline-v1")
    assert remaining == ["日本語タグ"]
