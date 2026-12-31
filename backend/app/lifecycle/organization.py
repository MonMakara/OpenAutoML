"""Lightweight tags & sanitized notes organization tools (Step 18 / AML-120)."""

import re
from typing import Any

from app.core.database import DatabaseManager
from app.lifecycle.exceptions import LifecycleError, LifecycleNotFoundError
from app.models.dataset import utc_now
from app.models.lifecycle import EntityNote
from app.repositories.lifecycle_repository import SQLAlchemyLifecycleRepository

VALID_TAG_ENTITY_TYPES: frozenset[str] = frozenset(
    {"experiment", "registered_model", "training_run", "optimization_run"}
)
VALID_NOTE_CATEGORIES: frozenset[str] = frozenset(
    {"rationale", "preprocessing", "model_config", "observation", "limitation", "general"}
)
MAX_TAG_LEN = 64
MAX_TAGS_PER_ENTITY = 20
MAX_NOTE_TITLE_LEN = 140
MAX_NOTE_CONTENT_LEN = 10_000

_HTML_TAG_RE = re.compile(
    r"<\s*/?\s*(?:script|iframe|object|embed|style|svg|img|link|meta)[^>]*>", re.IGNORECASE
)
_JS_SCHEME_RE = re.compile(r"javascript\s*:", re.IGNORECASE)
_EVENT_HANDLER_RE = re.compile(r"\bon[a-z]+\s*=", re.IGNORECASE)


def normalize_tag(raw_tag: str) -> str:
    """Validate and normalize a Unicode-safe tag without raw HTML characters."""
    cleaned = " ".join(str(raw_tag).strip().split()).lower()
    if not cleaned or len(cleaned) > MAX_TAG_LEN:
        raise LifecycleError(f"Tag must be 1..{MAX_TAG_LEN} characters.")
    if any(ch in cleaned for ch in ("<", ">", "\x00", "/", "\\")):
        raise LifecycleError("Tag contains prohibited characters.")
    return cleaned


def sanitize_note_text(text: str, *, max_len: int) -> str:
    """Strip unsafe HTML/script constructs while preserving Unicode & plain Markdown."""
    raw = str(text).replace("\x00", "").strip()
    if not raw:
        raise LifecycleError("Text content cannot be empty.")
    if len(raw) > max_len:
        raise LifecycleError(f"Text exceeds maximum length of {max_len} characters.")
    cleaned = _HTML_TAG_RE.sub("", raw)
    cleaned = _JS_SCHEME_RE.sub("blocked:", cleaned)
    cleaned = _EVENT_HANDLER_RE.sub("blocked=", cleaned)
    return cleaned.strip()


class OrganizationService:
    """Manages normalized tags and sanitized notes across experiments, models, and runs."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    @staticmethod
    def _validate_entity_type(entity_type: str) -> str:
        if entity_type not in VALID_TAG_ENTITY_TYPES:
            raise LifecycleError(f"Unsupported entity type '{entity_type}'.")
        return entity_type

    def add_tag(self, entity_type: str, entity_id: str, raw_tag: str) -> list[str]:
        et = self._validate_entity_type(entity_type)
        tag = normalize_tag(raw_tag)
        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            current = repo.list_tags(et, entity_id)
            if tag not in current and len(current) >= MAX_TAGS_PER_ENTITY:
                raise LifecycleError(f"Maximum {MAX_TAGS_PER_ENTITY} tags per entity reached.")
            repo.add_tag(et, entity_id, tag)
            return repo.list_tags(et, entity_id)

    def remove_tag(self, entity_type: str, entity_id: str, raw_tag: str) -> list[str]:
        et = self._validate_entity_type(entity_type)
        tag = normalize_tag(raw_tag)
        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            repo.remove_tag(et, entity_id, tag)
            return repo.list_tags(et, entity_id)

    def list_tags(self, entity_type: str, entity_id: str) -> list[str]:
        et = self._validate_entity_type(entity_type)
        with self._db.session_scope() as session:
            return SQLAlchemyLifecycleRepository(session).list_tags(et, entity_id)

    def create_note(
        self,
        *,
        entity_type: str,
        entity_id: str,
        title: str,
        content: str,
        category: str = "general",
    ) -> dict[str, Any]:
        et = self._validate_entity_type(entity_type)
        if category not in VALID_NOTE_CATEGORIES:
            raise LifecycleError(f"Unsupported note category '{category}'.")
        safe_title = sanitize_note_text(title, max_len=MAX_NOTE_TITLE_LEN)
        safe_content = sanitize_note_text(content, max_len=MAX_NOTE_CONTENT_LEN)
        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            note = repo.create_note(
                EntityNote(
                    entity_type=et,
                    entity_id=entity_id,
                    category=category,
                    title=safe_title,
                    content=safe_content,
                    created_at=utc_now(),
                    updated_at=utc_now(),
                )
            )
            return {
                "id": note.id,
                "entity_type": note.entity_type,
                "entity_id": note.entity_id,
                "category": note.category,
                "title": note.title,
                "content": note.content,
                "created_at": note.created_at.isoformat(),
                "updated_at": note.updated_at.isoformat(),
            }

    def list_notes(self, entity_type: str, entity_id: str) -> list[dict[str, Any]]:
        et = self._validate_entity_type(entity_type)
        with self._db.session_scope() as session:
            notes = SQLAlchemyLifecycleRepository(session).list_notes(et, entity_id)
            return [
                {
                    "id": n.id,
                    "entity_type": n.entity_type,
                    "entity_id": n.entity_id,
                    "category": n.category,
                    "title": n.title,
                    "content": n.content,
                    "created_at": n.created_at.isoformat(),
                    "updated_at": n.updated_at.isoformat(),
                }
                for n in notes
            ]

    def delete_note(self, note_id: str) -> None:
        with self._db.session_scope() as session:
            deleted = SQLAlchemyLifecycleRepository(session).delete_note(note_id)
            if not deleted:
                raise LifecycleNotFoundError(f"Note '{note_id}' not found.")
