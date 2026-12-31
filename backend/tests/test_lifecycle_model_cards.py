"""Tests for structured Model Cards separating auto facts from user fields (AML-120)."""

import io
from pathlib import Path

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.lifecycle.model_cards import HIGH_STAKES_SUITABILITY_DISCLAIMER, ModelCardService
from app.lifecycle.model_registry import ModelRegistryService
from tests.test_lifecycle_model_registry import _seed_training_artifact


def test_model_card_separates_auto_facts_user_fields_and_renders_markdown(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'cards.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    storage = LocalStorageService(settings.storage_dir)
    storage.ensure_directories()
    db = DatabaseManager(database_url=db_url)

    art_id, _ = _seed_training_artifact(db, storage, suffix="card1")
    reg_svc = ModelRegistryService(db_manager=db, storage_service=storage)
    reg = reg_svc.create_registered_model(
        name="Credit Risk Prototype",
        problem_type="binary_classification",
        target_column="y",
        initial_artifact_id=art_id,
        intended_use="Internal classroom demonstration only.",
        user_limitations="Trained on small synthetic dataset.",
    )
    mv_id = reg["latest_version"]["id"]

    card_svc = ModelCardService(db)
    card = card_svc.build_model_card(mv_id)
    assert card["auto_generated_facts"]["model_name"] == "Credit Risk Prototype"
    assert card["auto_generated_facts"]["version_number"] == 1
    assert card["auto_generated_facts"]["artifact_checksum"]
    assert (
        card["user_provided_descriptions"]["intended_use"]
        == "Internal classroom demonstration only."
    )
    assert HIGH_STAKES_SUITABILITY_DISCLAIMER in card["known_limitations"]
    assert card["auto_generated_facts"]["environment"] is None  # never fabricated!

    md = card_svc.render_markdown(card)
    assert "# Model Card: Credit Risk Prototype (v1)" in md
    assert "Internal classroom demonstration only." in md
    assert "not deployment approval" in md
    # Ensure no empty IO error
    assert io.StringIO(md).getvalue().startswith("# Model Card:")
