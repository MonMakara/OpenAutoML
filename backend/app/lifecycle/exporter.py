"""Safe portable experiment exports (JSON config, manifest, formula-safe CSV, Markdown) (AML-120)."""

import csv
import io
import json
import re
from typing import Any

from sqlalchemy import select

from app.core.database import DatabaseManager
from app.lifecycle.environment import EnvironmentSnapshotService
from app.lifecycle.exceptions import LifecycleError, LifecycleNotFoundError
from app.lifecycle.reproduction_manifest import ReproductionManifestBuilder
from app.models.dataset import Dataset, utc_now
from app.models.evaluation import ModelEvaluation
from app.models.experiment import DatasetSplit, Experiment
from app.models.lifecycle import ModelVersion, RegisteredModel
from app.models.optimization import OptimizationRun
from app.models.preprocessing import PreprocessingConfiguration
from app.models.training import TrainingCandidate, TrainingRun
from app.repositories.lifecycle_repository import SQLAlchemyLifecycleRepository

MAX_EXPORT_BYTES = 5 * 1024 * 1024  # 5 MiB safety bound
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection on exported CSV cells."""
    if value is None:
        return ""
    s = str(value)
    stripped = s.lstrip(" ")
    if stripped and stripped[0] in _FORMULA_PREFIXES:
        return "'" + s
    return s


def safe_export_filename(base: str, ext: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", base.strip())[:64].strip("._") or "experiment"
    return f"{cleaned}{ext}"


class ExperimentExportService:
    """Generates portable, path-free, secret-free experiment exports (excludes raw data & binaries)."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager
        self._manifest_builder = ReproductionManifestBuilder(db_manager)
        self._env_svc = EnvironmentSnapshotService(db_manager)

    def export_experiment(
        self,
        experiment_id: str,
        *,
        export_format: str = "json_config",
        run_type: str | None = None,
        run_id: str | None = None,
    ) -> tuple[bytes, str, str]:
        """Return `(content_bytes, media_type, safe_filename)` for requested portable format."""
        if export_format not in {"json_config", "reproduction_manifest", "csv_metrics", "markdown"}:
            raise LifecycleError(
                f"Unsupported export format '{export_format}'. "
                "Supported: json_config, reproduction_manifest, csv_metrics, markdown."
            )

        with self._db.session_scope() as session:
            exp = session.get(Experiment, experiment_id)
            if exp is None:
                raise LifecycleNotFoundError(f"Experiment '{experiment_id}' not found.")
            ds = session.get(Dataset, exp.dataset_id)
            prep = (
                session.get(PreprocessingConfiguration, exp.preprocessing_config_id)
                if exp.preprocessing_config_id
                else None
            )
            split = session.get(DatasetSplit, exp.latest_split_id) if exp.latest_split_id else None
            tr_runs = list(
                session.scalars(
                    select(TrainingRun)
                    .where(TrainingRun.experiment_id == experiment_id)
                    .order_by(TrainingRun.created_at.desc())
                ).all()
            )
            opt_runs = list(
                session.scalars(
                    select(OptimizationRun)
                    .where(OptimizationRun.experiment_id == experiment_id)
                    .order_by(OptimizationRun.created_at.desc())
                ).all()
            )
            evals = list(
                session.scalars(
                    select(ModelEvaluation)
                    .where(ModelEvaluation.experiment_id == experiment_id)
                    .order_by(ModelEvaluation.created_at.desc())
                ).all()
            )
            mvs = list(
                session.scalars(
                    select(ModelVersion)
                    .where(ModelVersion.experiment_id == experiment_id)
                    .order_by(ModelVersion.created_at.desc())
                ).all()
            )
            repo = SQLAlchemyLifecycleRepository(session)
            tags = repo.list_tags("experiment", experiment_id)

            exp_cfg = json.loads(exp.config_json) if exp.config_json else {}
            prep_cfg = json.loads(prep.config_json) if prep and prep.config_json else None

            if export_format == "reproduction_manifest":
                target_type = run_type
                target_run_id = run_id
                if not target_run_id:
                    if tr_runs:
                        target_type = "training"
                        target_run_id = tr_runs[0].id
                    elif opt_runs:
                        target_type = "optimization"
                        target_run_id = opt_runs[0].id
                    else:
                        raise LifecycleError(
                            "No training or optimization run exists yet to build a reproduction manifest."
                        )
                manifest = self._manifest_builder.build_manifest(
                    reference_run_type=target_type or "training",
                    reference_run_id=target_run_id,
                )
                raw_bytes = json.dumps(manifest, indent=2, allow_nan=False).encode("utf-8")
                media = "application/json"
                fname = safe_export_filename(f"{exp.name}_reproduction_manifest", ".json")

            elif export_format == "json_config":
                bundle = {
                    "export_schema_version": "1.0",
                    "exported_at": utc_now().isoformat(),
                    "exclusions_notice": (
                        "Raw datasets, row values, secret environment variables, local OS paths, "
                        "and executable model binaries are excluded by design."
                    ),
                    "experiment": {
                        "id": exp.id,
                        "name": exp.name,
                        "description": exp.description,
                        "problem_type": exp.problem_type,
                        "target_column": exp.target_column,
                        "version": exp.version,
                        "dataset_id": exp.dataset_id,
                        "dataset_display_name": ds.display_name if ds else None,
                        "dataset_checksum": exp.dataset_checksum,
                        "tags": tags,
                        "config": exp_cfg,
                    },
                    "preprocessing": (
                        {
                            "id": prep.id,
                            "name": prep.name,
                            "version": prep.version,
                            "config": prep_cfg,
                        }
                        if prep is not None
                        else None
                    ),
                    "split_metadata": (
                        {
                            "split_id": split.id,
                            "mode": split.mode,
                            "strategy": split.strategy,
                            "random_state": split.random_state,
                            "train_count": split.train_count,
                            "validation_count": split.validation_count,
                            "test_count": split.test_count,
                            "manifest_sha256": split.manifest_sha256,
                        }
                        if split is not None
                        else None
                    ),
                    "evaluation_summaries": [
                        {
                            "evaluation_id": e.id,
                            "evaluation_source": e.evaluation_source,
                            "model_id": e.model_id,
                            "primary_metric": e.primary_metric,
                            "primary_metric_value": e.primary_metric_value,
                            "status": e.status,
                        }
                        for e in evals[:25]
                    ],
                    "registered_models": [
                        {
                            "model_version_id": mv.id,
                            "registered_model_name": (
                                session.get(RegisteredModel, mv.registered_model_id).name
                                if session.get(RegisteredModel, mv.registered_model_id)
                                else None
                            ),
                            "version_number": mv.version_number,
                            "lifecycle_state": mv.lifecycle_state,
                            "artifact_checksum": mv.artifact_checksum,
                        }
                        for mv in mvs[:25]
                    ],
                }
                raw_bytes = json.dumps(bundle, indent=2, allow_nan=False).encode("utf-8")
                media = "application/json"
                fname = safe_export_filename(f"{exp.name}_config", ".json")

            elif export_format == "csv_metrics":
                buf = io.StringIO()
                writer = csv.writer(buf)
                writer.writerow(
                    [
                        "record_type",
                        "run_or_eval_id",
                        "name",
                        "model_id",
                        "evaluation_source",
                        "primary_metric",
                        "primary_metric_value",
                        "status",
                        "created_at",
                    ]
                )
                for tr in tr_runs:
                    cands = list(
                        session.scalars(
                            select(TrainingCandidate)
                            .where(TrainingCandidate.training_run_id == tr.id)
                            .order_by(TrainingCandidate.rank.asc().nullslast())
                        ).all()
                    )
                    for c in cands:
                        writer.writerow(
                            [
                                sanitize_csv_cell("training_candidate"),
                                sanitize_csv_cell(tr.id),
                                sanitize_csv_cell(tr.name),
                                sanitize_csv_cell(c.model_id),
                                sanitize_csv_cell(
                                    c.evaluation_source or tr.evaluation_source or "cv"
                                ),
                                sanitize_csv_cell(c.primary_metric_name),
                                sanitize_csv_cell(c.primary_metric_value),
                                sanitize_csv_cell(c.status),
                                sanitize_csv_cell(tr.created_at.isoformat()),
                            ]
                        )
                for opt in opt_runs:
                    writer.writerow(
                        [
                            sanitize_csv_cell("optimization_run"),
                            sanitize_csv_cell(opt.id),
                            sanitize_csv_cell(opt.name),
                            sanitize_csv_cell(opt.method),
                            sanitize_csv_cell(opt.evaluation_source or "cv"),
                            sanitize_csv_cell(opt.primary_metric),
                            sanitize_csv_cell(opt.best_score),
                            sanitize_csv_cell(opt.status),
                            sanitize_csv_cell(opt.created_at.isoformat()),
                        ]
                    )
                for ev in evals:
                    writer.writerow(
                        [
                            sanitize_csv_cell("model_evaluation"),
                            sanitize_csv_cell(ev.id),
                            sanitize_csv_cell(ev.name),
                            sanitize_csv_cell(ev.model_id),
                            sanitize_csv_cell(ev.evaluation_source),
                            sanitize_csv_cell(ev.primary_metric),
                            sanitize_csv_cell(ev.primary_metric_value),
                            sanitize_csv_cell(ev.status),
                            sanitize_csv_cell(ev.created_at.isoformat()),
                        ]
                    )
                raw_bytes = buf.getvalue().encode("utf-8")
                media = "text/csv; charset=utf-8"
                fname = safe_export_filename(f"{exp.name}_metrics", ".csv")

            else:  # markdown
                lines = [
                    f"# Experiment Summary: {exp.name}",
                    "",
                    f"- **Experiment ID:** `{exp.id}`",
                    f"- **Problem Type:** `{exp.problem_type}`",
                    f"- **Target Column:** `{exp.target_column}`",
                    f"- **Dataset:** {ds.display_name if ds else exp.dataset_id} (`{exp.dataset_checksum[:12]}`)",
                    f"- **Configuration Version:** v{exp.version}",
                    f"- **Tags:** {', '.join(tags) if tags else 'None'}",
                    "",
                    "## Run & Evaluation Counts",
                    f"- Training runs: {len(tr_runs)}",
                    f"- Optimization runs: {len(opt_runs)}",
                    f"- Evaluation records: {len(evals)}",
                    f"- Registered model versions: {len(mvs)}",
                    "",
                    "> **Privacy & Portability Notice:** Raw datasets, row values, secrets, "
                    "internal OS paths, and model binaries are excluded from this export.",
                ]
                raw_bytes = ("\n".join(lines) + "\n").encode("utf-8")
                media = "text/markdown; charset=utf-8"
                fname = safe_export_filename(f"{exp.name}_summary", ".md")

        if len(raw_bytes) > MAX_EXPORT_BYTES:
            raise LifecycleError(
                f"Export size ({len(raw_bytes)} bytes) exceeds maximum allowed limit ({MAX_EXPORT_BYTES} bytes)."
            )
        return raw_bytes, media, fname
