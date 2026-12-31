"""Compatible cross-experiment, historical run, and model version comparison (Step 17 / AML-120)."""

import json
from typing import Any

from sqlalchemy import select

from app.core.database import DatabaseManager
from app.lifecycle.config_versions import diff_configurations
from app.models.experiment import Experiment
from app.models.lifecycle import ModelVersion, RegisteredModel
from app.models.optimization import OptimizationRun
from app.models.training import TrainingCandidate, TrainingRun

MINIMIZE_METRICS: frozenset[str] = frozenset(
    {"rmse", "mse", "mae", "median_ae", "mape", "smape", "msle", "rmsle", "log_loss", "brier_score"}
)


class HistoricalComparisonService:
    """Compares training runs, optimization runs, and model versions with strict protocol checks."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    def compare_historical_entries(
        self,
        *,
        training_run_ids: list[str] | None = None,
        optimization_run_ids: list[str] | None = None,
        model_version_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        entries: list[dict[str, Any]] = []
        with self._db.session_scope() as session:
            for rid in (training_run_ids or [])[:20]:
                tr = session.get(TrainingRun, rid)
                if tr is None:
                    continue
                exp = session.get(Experiment, tr.experiment_id)
                top = session.scalar(
                    select(TrainingCandidate)
                    .where(
                        TrainingCandidate.training_run_id == tr.id,
                        TrainingCandidate.status == "completed",
                    )
                    .order_by(TrainingCandidate.rank.asc().nullslast())
                    .limit(1)
                )
                entries.append(
                    {
                        "entry_type": "training_run",
                        "id": tr.id,
                        "label": tr.name,
                        "experiment_id": tr.experiment_id,
                        "dataset_id": tr.dataset_id,
                        "dataset_checksum": tr.dataset_checksum,
                        "target_column": exp.target_column if exp else "",
                        "problem_type": tr.problem_type,
                        "split_id": tr.split_id,
                        "evaluation_source": tr.evaluation_source or "cross_validation",
                        "primary_metric": tr.primary_metric,
                        "primary_metric_value": top.primary_metric_value if top else None,
                        "model_id": top.model_id if top else None,
                        "config": json.loads(tr.run_config_json) if tr.run_config_json else {},
                        "created_at": tr.created_at.isoformat(),
                    }
                )

            for oid in (optimization_run_ids or [])[:20]:
                opt = session.get(OptimizationRun, oid)
                if opt is None:
                    continue
                exp = session.get(Experiment, opt.experiment_id)
                entries.append(
                    {
                        "entry_type": "optimization_run",
                        "id": opt.id,
                        "label": opt.name,
                        "experiment_id": opt.experiment_id,
                        "dataset_id": opt.dataset_id,
                        "dataset_checksum": opt.dataset_checksum,
                        "target_column": exp.target_column if exp else "",
                        "problem_type": opt.problem_type,
                        "split_id": opt.split_id,
                        "evaluation_source": opt.evaluation_source or "cross_validation",
                        "primary_metric": opt.primary_metric,
                        "primary_metric_value": opt.best_score,
                        "model_id": opt.method,
                        "config": json.loads(opt.run_config_json) if opt.run_config_json else {},
                        "created_at": opt.created_at.isoformat(),
                    }
                )

            for vid in (model_version_ids or [])[:20]:
                mv = session.get(ModelVersion, vid)
                if mv is None:
                    continue
                reg = session.get(RegisteredModel, mv.registered_model_id)
                # Pull development evaluation score only (NEVER auto-rank on held_out_test!)
                tr = session.get(TrainingRun, mv.training_run_id) if mv.training_run_id else None
                opt = (
                    session.get(OptimizationRun, mv.optimization_run_id)
                    if mv.optimization_run_id
                    else None
                )
                metric_name = tr.primary_metric if tr else (opt.primary_metric if opt else "")
                metric_val = None
                if tr and mv.candidate_or_trial_id:
                    c = session.get(TrainingCandidate, mv.candidate_or_trial_id)
                    metric_val = c.primary_metric_value if c else None
                elif opt:
                    metric_val = opt.best_score
                entries.append(
                    {
                        "entry_type": "model_version",
                        "id": mv.id,
                        "label": f"{reg.name if reg else 'Model'} v{mv.version_number}",
                        "experiment_id": mv.experiment_id,
                        "dataset_id": mv.dataset_id,
                        "dataset_checksum": mv.dataset_checksum,
                        "target_column": mv.target_column,
                        "problem_type": mv.problem_type,
                        "split_id": mv.split_id,
                        "evaluation_source": (
                            tr.evaluation_source
                            if tr and tr.evaluation_source
                            else "cross_validation"
                        ),
                        "primary_metric": metric_name,
                        "primary_metric_value": metric_val,
                        "model_id": mv.model_id,
                        "config": (
                            json.loads(mv.hyperparameters_json) if mv.hyperparameters_json else {}
                        ),
                        "created_at": mv.created_at.isoformat(),
                    }
                )

        if not entries:
            return {
                "directly_comparable": False,
                "ranking_allowed": False,
                "incompatibility_reasons": ["No historical entries selected for comparison."],
                "entries": [],
                "config_diffs": [],
                "policy_notice": (
                    "Incompatible datasets, splits, metrics, or held-out test evaluations are "
                    "never silently ranked together."
                ),
            }

        anchor = entries[0]
        reasons: list[str] = []
        for idx, item in enumerate(entries[1:], start=2):
            if item["dataset_id"] != anchor["dataset_id"] or (
                item["dataset_checksum"] != anchor["dataset_checksum"]
            ):
                reasons.append(
                    f"Entry #{idx} ('{item['label']}') uses a different dataset version/checksum."
                )
            if item["problem_type"] != anchor["problem_type"]:
                reasons.append(
                    f"Entry #{idx} ('{item['label']}') has different problem_type "
                    f"({item['problem_type']} vs {anchor['problem_type']})."
                )
            if item["target_column"] != anchor["target_column"]:
                reasons.append(
                    f"Entry #{idx} ('{item['label']}') targets '{item['target_column']}' "
                    f"instead of '{anchor['target_column']}'."
                )
            if item["split_id"] != anchor["split_id"]:
                reasons.append(f"Entry #{idx} ('{item['label']}') uses a different split manifest.")
            if item["primary_metric"] != anchor["primary_metric"]:
                reasons.append(
                    f"Entry #{idx} ('{item['label']}') uses metric '{item['primary_metric']}' "
                    f"instead of '{anchor['primary_metric']}'."
                )
            if item["evaluation_source"] == "held_out_test":
                reasons.append(
                    f"Entry #{idx} ('{item['label']}') is a held-out test evaluation and is "
                    "excluded from automated model selection ranking."
                )

        if anchor["evaluation_source"] == "held_out_test":
            reasons.append(
                "Held-out test evaluations are never used for automated model selection ranking."
            )

        directly_comparable = len(reasons) == 0
        ranking_allowed = directly_comparable and len(entries) >= 2

        if ranking_allowed:
            minimize = anchor["primary_metric"] in MINIMIZE_METRICS
            valid = [e for e in entries if isinstance(e.get("primary_metric_value"), (int, float))]
            valid.sort(
                key=lambda e: float(e["primary_metric_value"]),
                reverse=not minimize,
            )
            for rank_idx, item in enumerate(valid, start=1):
                item["rank"] = rank_idx
            for item in entries:
                item.setdefault("rank", None)
        else:
            for item in entries:
                item["rank"] = None

        config_diffs = [
            {
                "base_id": anchor["id"],
                "target_id": other["id"],
                "changes": diff_configurations(anchor["config"], other["config"]),
            }
            for other in entries[1:]
        ]

        return {
            "directly_comparable": directly_comparable,
            "ranking_allowed": ranking_allowed,
            "incompatibility_reasons": reasons,
            "entries": entries,
            "config_diffs": config_diffs,
            "policy_notice": (
                "Metrics across different dataset versions, splits, or evaluation protocols are "
                "shown descriptively only and are never silently ranked."
            ),
        }
