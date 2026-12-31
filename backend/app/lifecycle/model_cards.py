"""Structured Model Cards separating auto-generated facts from user descriptions (Step 11 / AML-120)."""

import json
from typing import Any

from sqlalchemy import select

from app.core.database import DatabaseManager
from app.lifecycle.exceptions import LifecycleNotFoundError
from app.models.dataset import Dataset
from app.models.evaluation import ModelEvaluation
from app.models.experiment import DatasetSplit, Experiment
from app.models.explainability import ExplainabilityRun
from app.models.lifecycle import (
    DatasetVersion,
    EnvironmentSnapshot,
    ModelVersion,
    RegisteredModel,
)
from app.models.preprocessing import PreprocessingConfiguration
from app.models.training import TrainingRun

HIGH_STAKES_SUITABILITY_DISCLAIMER = (
    "Evaluation scores alone do not establish suitability for high-stakes medical, financial, "
    "legal, employment, or safety-critical decisions. Independent domain review, fairness "
    "auditing, and operational testing are required before real-world use."
)


class ModelCardService:
    """Assembles honest, exportable model cards without fabricating intended uses or fairness claims."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    def build_model_card(self, model_version_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            mv = session.get(ModelVersion, model_version_id)
            if mv is None:
                raise LifecycleNotFoundError(f"Model version '{model_version_id}' not found.")
            reg = session.get(RegisteredModel, mv.registered_model_id)
            if reg is None:
                raise LifecycleNotFoundError("Parent registered model not found.")

            ds = session.get(Dataset, mv.dataset_id) if mv.dataset_id else None
            ds_ver = (
                session.get(DatasetVersion, mv.dataset_version_id)
                if mv.dataset_version_id
                else None
            )
            exp = session.get(Experiment, mv.experiment_id) if mv.experiment_id else None
            split = session.get(DatasetSplit, mv.split_id) if mv.split_id else None
            prep = (
                session.get(PreprocessingConfiguration, exp.preprocessing_config_id)
                if exp and exp.preprocessing_config_id
                else None
            )
            tr_run = session.get(TrainingRun, mv.training_run_id) if mv.training_run_id else None
            env_snap = (
                session.get(EnvironmentSnapshot, mv.environment_snapshot_id)
                if mv.environment_snapshot_id
                else None
            )

            evals = list(
                session.scalars(
                    select(ModelEvaluation)
                    .where(
                        ModelEvaluation.artifact_id == mv.artifact_id,
                        ModelEvaluation.status == "completed",
                    )
                    .order_by(ModelEvaluation.created_at.desc())
                ).all()
            )
            xai_runs = list(
                session.scalars(
                    select(ExplainabilityRun)
                    .where(
                        ExplainabilityRun.artifact_id == mv.artifact_id,
                        ExplainabilityRun.status == "completed",
                    )
                    .order_by(ExplainabilityRun.created_at.desc())
                ).all()
            )

            exp_cfg = json.loads(exp.config_json) if exp and exp.config_json else {}
            cv_cfg = exp_cfg.get("cross_validation", {})

            eval_summaries = []
            baseline_comparisons = []
            for ev in evals:
                metrics_sum = json.loads(ev.metrics_summary_json) if ev.metrics_summary_json else {}
                eval_summaries.append(
                    {
                        "evaluation_id": ev.id,
                        "evaluation_source": ev.evaluation_source,
                        "is_immutable": bool(ev.is_immutable),
                        "primary_metric": ev.primary_metric,
                        "primary_metric_value": ev.primary_metric_value,
                        "n_observations": ev.n_observations,
                        "completed_at": ev.completed_at.isoformat() if ev.completed_at else None,
                    }
                )
                if isinstance(metrics_sum, dict) and metrics_sum.get("baseline_comparison"):
                    baseline_comparisons.append(
                        {
                            "evaluation_id": ev.id,
                            "comparison": metrics_sum["baseline_comparison"],
                        }
                    )

            xai_methods: set[str] = set()
            for xr in xai_runs:
                req_m = json.loads(xr.requested_methods_json) if xr.requested_methods_json else []
                for m in req_m:
                    xai_methods.add(str(m))

            known_limitations = [HIGH_STAKES_SUITABILITY_DISCLAIMER]
            if not eval_summaries:
                known_limitations.append(
                    "No completed model evaluation records are linked to this version yet."
                )
            if env_snap is None:
                known_limitations.append(
                    "Execution environment snapshot was not recorded for this historical artifact."
                )

            return {
                "schema_version": "1.0",
                "model_version_id": mv.id,
                "auto_generated_facts": {
                    "model_name": reg.name,
                    "version_number": mv.version_number,
                    "lifecycle_state": mv.lifecycle_state,
                    "algorithm_id": mv.model_id,
                    "algorithm_display_name": mv.model_display_name,
                    "problem_type": mv.problem_type,
                    "target_column": mv.target_column,
                    "selected_input_features": (
                        json.loads(mv.input_features_json) if mv.input_features_json else []
                    ),
                    "hyperparameters": (
                        json.loads(mv.hyperparameters_json) if mv.hyperparameters_json else {}
                    ),
                    "dataset": {
                        "dataset_id": mv.dataset_id,
                        "display_name": ds.display_name if ds else None,
                        "dataset_version_id": mv.dataset_version_id,
                        "dataset_version_number": ds_ver.version_number if ds_ver else None,
                        "dataset_checksum": mv.dataset_checksum,
                        "row_count": (
                            ds_ver.row_count if ds_ver else (ds.row_count if ds else None)
                        ),
                        "column_count": (
                            ds_ver.column_count if ds_ver else (ds.column_count if ds else None)
                        ),
                    },
                    "preprocessing": (
                        {
                            "configuration_id": prep.id,
                            "name": prep.name,
                            "version": prep.version,
                        }
                        if prep is not None
                        else None
                    ),
                    "validation_protocol": {
                        "split_id": mv.split_id,
                        "split_mode": split.mode if split else None,
                        "split_strategy": split.strategy if split else None,
                        "train_count": split.train_count if split else None,
                        "validation_count": split.validation_count if split else None,
                        "test_count": split.test_count if split else None,
                        "cross_validation": cv_cfg or None,
                    },
                    "evaluation_results": eval_summaries,
                    "baseline_comparisons": baseline_comparisons,
                    "available_explainability_methods": sorted(xai_methods),
                    "training_date": (
                        tr_run.completed_at.isoformat()
                        if tr_run and tr_run.completed_at
                        else mv.created_at.isoformat()
                    ),
                    "environment": (
                        {
                            "snapshot_id": env_snap.id,
                            "app_version": env_snap.app_version,
                            "python_version": env_snap.python_version,
                            "os_name": env_snap.os_name,
                            "cpu_architecture": env_snap.cpu_architecture,
                            "packages": json.loads(env_snap.packages_json or "{}"),
                        }
                        if env_snap is not None
                        else None
                    ),
                    "artifact_checksum": mv.artifact_checksum,
                },
                "user_provided_descriptions": {
                    "intended_use": mv.intended_use or "Not provided by user.",
                    "user_limitations": mv.user_limitations or "Not provided by user.",
                    "description": mv.description or reg.description or "Not provided by user.",
                },
                "known_limitations": known_limitations,
                "disclaimers": {
                    "suitability": HIGH_STAKES_SUITABILITY_DISCLAIMER,
                    "fairness_assessment": (
                        "No automated fairness or demographic bias audit has been fabricated."
                    ),
                },
            }

    @staticmethod
    def render_markdown(card: dict[str, Any]) -> str:
        facts = card["auto_generated_facts"]
        user = card["user_provided_descriptions"]
        lines = [
            f"# Model Card: {facts['model_name']} (v{facts['version_number']})",
            "",
            "## Auto-Generated Facts",
            f"- **Algorithm:** {facts['algorithm_display_name']} (`{facts['algorithm_id']}`)",
            f"- **Problem Type:** `{facts['problem_type']}`",
            f"- **Target Column:** `{facts['target_column']}`",
            f"- **Lifecycle State:** `{facts['lifecycle_state']}` *(organizational only; not deployment approval)*",
            f"- **Artifact SHA-256:** `{facts['artifact_checksum']}`",
            f"- **Training / Registration Date:** {facts['training_date']}",
            f"- **Input Features ({len(facts['selected_input_features'])}):** "
            + (", ".join(facts["selected_input_features"]) or "Unavailable"),
            "",
            "## User-Provided Descriptions",
            f"- **Intended Use:** {user['intended_use']}",
            f"- **Description:** {user['description']}",
            f"- **User-Provided Limitations:** {user['user_limitations']}",
            "",
            "## Recorded Evaluation Results",
        ]
        if facts["evaluation_results"]:
            for ev in facts["evaluation_results"]:
                lines.append(
                    f"- `{ev['evaluation_source']}` — {ev['primary_metric']} = "
                    f"{ev['primary_metric_value']} (n={ev['n_observations']})"
                )
        else:
            lines.append("- No completed evaluation records linked.")

        lines.extend(["", "## Known Limitations & Disclaimers"])
        for lim in card.get("known_limitations", []):
            lines.append(f"- {lim}")
        return "\n".join(lines) + "\n"
