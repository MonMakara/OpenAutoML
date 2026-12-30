"""Safe JSON export and validated import for declarative preprocessing configurations."""

import json
from pathlib import Path
import re
from typing import Any

import pandas as pd
from pydantic import ValidationError

from app.ml_engine.preprocessing.common import (
    MAX_CONFIG_IMPORT_BYTES,
    PREPROCESSING_SCHEMA_VERSION,
    PreprocessingConfigError,
)
from app.ml_engine.preprocessing.config import (
    PreprocessingConfig,
    validate_preprocessing_config,
)

_FORBIDDEN_IMPORT_EXTENSIONS = frozenset({".pkl", ".pickle", ".joblib", ".dill", ".pt", ".h5"})
_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def build_safe_config_filename(name: str) -> str:
    slug = _SAFE_SLUG_RE.sub("-", (name or "preprocessing").strip()).strip("-_")[:60]
    if not slug:
        slug = "preprocessing"
    return f"{slug}-preprocessing-config.json"


def export_preprocessing_config_json(config: PreprocessingConfig) -> tuple[bytes, str]:
    """Serialize a declarative PreprocessingConfig into strict RFC 8259 JSON bytes."""
    payload = config.model_dump(mode="json")
    payload["schema_version"] = PREPROCESSING_SCHEMA_VERSION
    encoded = json.dumps(payload, indent=2, allow_nan=False).encode()
    return encoded, build_safe_config_filename(config.name)


def _reject_non_finite_json_constant(constant: str) -> None:
    raise PreprocessingConfigError(
        f"Imported JSON contains unsupported non-finite constant '{constant}'."
    )


def import_preprocessing_config_json(
    raw_bytes: bytes,
    df: pd.DataFrame,
    *,
    dataset_id: str,
    dataset_checksum: str,
    filename: str | None = None,
    max_bytes: int = MAX_CONFIG_IMPORT_BYTES,
) -> dict[str, Any]:
    """Validate an uploaded JSON preprocessing configuration against a target dataset.

    Never accepts pickle, joblib, or binary payloads; never executes arbitrary code.
    """
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in _FORBIDDEN_IMPORT_EXTENSIONS:
            raise PreprocessingConfigError(
                f"Refusing unsafe serialized file format '{ext}'. "
                "Only declarative '.json' preprocessing configurations are permitted."
            )
        if ext and ext != ".json":
            raise PreprocessingConfigError(
                f"Unsupported configuration file extension '{ext}'. Expected '.json'."
            )

    if not raw_bytes:
        raise PreprocessingConfigError("Imported configuration file is empty.")

    if len(raw_bytes) > max_bytes:
        raise PreprocessingConfigError(
            f"Imported configuration exceeds maximum allowed size ({max_bytes} bytes)."
        )

    if b"\x00" in raw_bytes:
        raise PreprocessingConfigError(
            "Binary or NUL-byte content detected; only UTF-8 JSON configurations are permitted."
        )

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PreprocessingConfigError("Configuration must be valid UTF-8 text JSON.") from exc

    try:
        raw_obj = json.loads(text, parse_constant=_reject_non_finite_json_constant)
    except json.JSONDecodeError as exc:
        raise PreprocessingConfigError(f"Malformed JSON configuration: {exc.msg}.") from exc

    if not isinstance(raw_obj, dict):
        raise PreprocessingConfigError("Preprocessing configuration JSON must be an object.")

    try:
        parsed = PreprocessingConfig.model_validate(raw_obj)
    except ValidationError as exc:
        first_err = exc.errors()[0]["msg"] if exc.errors() else "Schema validation failed."
        raise PreprocessingConfigError(f"Invalid preprocessing configuration: {first_err}") from exc

    validation = validate_preprocessing_config(parsed, df, dataset_checksum=dataset_checksum)
    bound_config = parsed.model_copy(
        update={
            "dataset_id": dataset_id,
            "dataset_checksum": dataset_checksum,
        }
    )

    return {
        "config": bound_config.model_dump(mode="json"),
        "validation": validation,
        "ready_to_save": bool(validation["valid"]),
    }
