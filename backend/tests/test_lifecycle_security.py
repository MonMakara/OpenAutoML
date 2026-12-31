"""Security & privacy regression audit tests for Milestone 12 (Step 31)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.database import Base, DatabaseManager
from app.core.storage import LocalStorageService
from app.lifecycle.environment import collect_runtime_environment
from app.lifecycle.exceptions import (
    ArtifactReferenceError,
    ImportValidationError,
    LifecycleError,
    ModelRegistryError,
)
from app.lifecycle.exporter import ExperimentExportService
from app.lifecycle.importer import ExperimentImportService
from app.lifecycle.model_registry import ModelRegistryService
from app.lifecycle.organization import OrganizationService
from app.lifecycle.reference_lifecycle import ReferenceLifecycleService
from app.models.dataset import Dataset
from app.models.evaluation import ModelEvaluation
from app.models.experiment import Experiment
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun


def test_lifecycle_domain_ast_forbids_web_pickle_joblib_subprocess_eval() -> None:
    lifecycle_dir = Path(__file__).resolve().parents[1] / "app" / "lifecycle"
    forbidden_modules = {"fastapi", "starlette", "pickle", "joblib", "subprocess"}
    forbidden_calls = {"eval", "exec", "__import__"}

    for py_file in sorted(lifecycle_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_modules, f"{py_file.name} imports {root}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden_modules, f"{py_file.name} imports from {root}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden_calls, (
                    f"{py_file.name} calls forbidden builtin {node.func.id}"
                )


def test_untrusted_import_blocks_malicious_payloads_and_requires_confirmation(
    tmp_path: Path,
) -> None:
    db_manager = DatabaseManager(f"sqlite:///{tmp_path / 'sec_imp.db'}")
    Base.metadata.create_all(db_manager.engine)
    importer = ExperimentImportService(db_manager)

    # 1. Binary / pickle / joblib filename blocked
    for bad_name in ("model.joblib", "weights.pkl", "exploit.pickle"):
        with pytest.raises(ImportValidationError):
            importer.validate_and_preview_import(b"{}", filename=bad_name)

    # 2. Oversized payload (> 512 KiB) blocked
    with pytest.raises(ImportValidationError):
        importer.validate_and_preview_import(b" " * (512 * 1024 + 64))

    # 3. NUL bytes, NaN, forbidden keys (__reduce__, storage_key) blocked
    for payload in (
        b'{"name":"x\x00y"}',
        b'{"val": NaN}',
        b'{"__reduce__": ["os.system", ["id"]]}',
        b'{"storage_key": "../../etc/passwd"}',
    ):
        with pytest.raises(ImportValidationError):
            importer.validate_and_preview_import(payload)

    # 4. Confirmed review gate strictly enforced
    with pytest.raises(ImportValidationError):
        importer.create_experiment_from_import(
            b'{"export_type":"experiment_config","experiment":{"name":"A","problem_type":"regression","target_column":"y"}}',
            target_dataset_id="ds-missing",
            confirmed_review=False,
        )
    db_manager.dispose()


def test_environment_and_exports_never_leak_secrets_os_paths_or_csv_formulas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value-999")
    monkeypatch.setenv("DATABASE_PASSWORD", "ultra-secret-pass-777")

    env_payload = json.dumps(collect_runtime_environment())
    assert "sk-super-secret-value-999" not in env_payload
    assert "ultra-secret-pass-777" not in env_payload
    assert str(Path.home()) not in env_payload

    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'sec_exp.db'}",
        storage_dir=tmp_path / "storage",
    )
    db_manager = DatabaseManager(settings.database_url)
    Base.metadata.create_all(db_manager.engine)
    storage = LocalStorageService(base_dir=settings.storage_dir)
    storage.ensure_directories()

    csv_raw = b"secret_row_col,target\nPRIVATE_PII_ROW_VALUE,1\n"
    ds_key, _ = storage.save_bytes("datasets", csv_raw, ".csv")
    ds_sha = hashlib.sha256(csv_raw).hexdigest()

    with db_manager.session_scope() as db:
        ds = Dataset(
            display_name="=CMD|' /C calc'!A0",
            original_filename="safe.csv",
            storage_key=ds_key,
            file_format="csv",
            file_size_bytes=len(csv_raw),
            sha256_checksum=ds_sha,
            row_count=1,
            column_count=2,
            status="ready",
        )
        db.add(ds)
        db.flush()
        exp = Experiment(
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            name='=HYPERLINK("http://evil")',
            problem_type="binary_classification",
            target_column="target",
            config_json="{}",
            status="draft",
        )
        db.add(exp)
        db.flush()
        run = TrainingRun(
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id="split-sec",
            name="+SUM(A1:A2)",
            problem_type="binary_classification",
            primary_metric="accuracy",
            run_config_json="{}",
            snapshot_json="{}",
            status="completed",
        )
        db.add(run)
        db.flush()
        db.add(
            TrainingCandidate(
                training_run_id=run.id,
                model_id="logistic_regression",
                display_name="@EVIL_FORMULA",
                label="@EVIL_FORMULA",
                primary_metric_name="accuracy",
                primary_metric_value=0.9,
                hyperparameters_json="{}",
                status="completed",
            )
        )
        db.add(
            ModelEvaluation(
                experiment_id=exp.id,
                dataset_id=ds.id,
                dataset_checksum=ds_sha,
                split_id="split-sec",
                training_run_id=run.id,
                model_id="logistic_regression",
                display_name="LR",
                name="@EVIL_FORMULA",
                problem_type="binary_classification",
                evaluation_source="cross_validation",
                primary_metric="accuracy",
                primary_metric_value=0.9,
                status="completed",
                idempotency_fingerprint="fp-sec-1",
            )
        )
        db.commit()
        exp_id = exp.id

    exporter = ExperimentExportService(db_manager)
    for fmt in ("json_config", "markdown", "csv_metrics"):
        data, _, _ = exporter.export_experiment(exp_id, export_format=fmt)
        text = data.decode("utf-8")
        assert "PRIVATE_PII_ROW_VALUE" not in text
        assert ds_key not in text
        assert str(tmp_path) not in text
        assert "sk-super-secret-value-999" not in text

    csv_bytes, _, _ = exporter.export_experiment(exp_id, export_format="csv_metrics")
    csv_text = csv_bytes.decode("utf-8")
    # Every formula-starting cell must be safely prefixed with single quote
    assert "'+SUM(A1:A2)" in csv_text
    assert "'@EVIL_FORMULA" in csv_text
    db_manager.dispose()


def test_xss_sanitization_artifact_tamper_rejection_and_reference_lock(tmp_path: Path) -> None:
    db_manager = DatabaseManager(f"sqlite:///{tmp_path / 'sec_reg.db'}")
    Base.metadata.create_all(db_manager.engine)
    storage = LocalStorageService(base_dir=tmp_path / "storage")
    storage.ensure_directories()

    org = OrganizationService(db_manager)
    with pytest.raises(LifecycleError):
        org.add_tag("experiment", "exp-1", "<script>alert(1)</script>")

    note = org.create_note(
        entity_type="experiment",
        entity_id="exp-1",
        title="Check <script>evil()</script>",
        content="Body <img src=x onerror=alert(1)> javascript:alert(2) safe",
        category="observation",
    )
    assert "<script>" not in note["title"].lower()
    assert "<img" not in note["content"].lower()
    assert "javascript:" not in note["content"].lower()
    assert "onerror=" not in note["content"].lower()

    # Artifact tamper detection on registration and post-registration verification
    csv_raw = b"x,y\n1,0\n2,1\n"
    ds_key, _ = storage.save_bytes("datasets", csv_raw, ".csv")
    ds_sha = hashlib.sha256(csv_raw).hexdigest()
    art_bytes = b"original-trusted-model-bytes"
    art_key, art_path = storage.save_bytes("models", art_bytes, ".joblib")
    art_sha = hashlib.sha256(art_bytes).hexdigest()

    with db_manager.session_scope() as db:
        ds = Dataset(
            display_name="Sec DS",
            original_filename="sec.csv",
            storage_key=ds_key,
            file_format="csv",
            file_size_bytes=len(csv_raw),
            sha256_checksum=ds_sha,
            row_count=2,
            column_count=2,
            status="ready",
        )
        db.add(ds)
        db.flush()
        exp = Experiment(
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            name="Sec Exp",
            problem_type="binary_classification",
            target_column="y",
            config_json="{}",
            status="draft",
        )
        db.add(exp)
        db.flush()
        run = TrainingRun(
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id="s-1",
            name="Run",
            problem_type="binary_classification",
            primary_metric="accuracy",
            run_config_json="{}",
            snapshot_json="{}",
            status="completed",
        )
        db.add(run)
        db.flush()
        cand = TrainingCandidate(
            training_run_id=run.id,
            model_id="logistic_regression",
            display_name="LR",
            label="LR",
            primary_metric_name="accuracy",
            hyperparameters_json="{}",
            status="completed",
        )
        db.add(cand)
        db.flush()
        art = TrainingArtifact(
            training_run_id=run.id,
            candidate_id=cand.id,
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id="s-1",
            model_id="logistic_regression",
            storage_key=art_key,
            sha256_checksum=art_sha,
            size_bytes=len(art_bytes),
            refit_partitions_json='["train"]',
            refit_row_count=1,
            held_out_test_row_count=1,
            metadata_json='{"input_features": ["x"]}',
        )
        db.add(art)
        db.commit()
        art_id = art.id

    reg = ModelRegistryService(db_manager=db_manager, storage_service=storage)
    rm = reg.create_registered_model(
        name="Sec Model",
        problem_type="binary_classification",
        target_column="y",
        initial_artifact_id=art_id,
        initial_artifact_source="training",
    )
    mv_id = rm["latest_version"]["id"]
    assert reg.verify_version_integrity(mv_id)["verified"] is True

    # Reference lock blocks deleting artifact while registered
    ref_svc = ReferenceLifecycleService(db_manager=db_manager, storage_service=storage)
    with pytest.raises(ArtifactReferenceError):
        ref_svc.safe_delete_artifact("training", art_id, force=True)

    # Tamper with artifact bytes on disk -> integrity fails AND re-registration is blocked
    art_path.write_bytes(b"TAMPERED-MALICIOUS-BYTES")
    assert reg.verify_version_integrity(mv_id)["verified"] is False
    with pytest.raises(ModelRegistryError, match="checksum|mismatch|integrity"):
        reg.register_version(rm["id"], artifact_id=art_id, artifact_source="training")

    db_manager.dispose()
