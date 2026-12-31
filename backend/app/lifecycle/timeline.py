"""Unified experiment activity timeline aggregating persisted lifecycle & execution records (AML-120)."""

from typing import Any

from sqlalchemy import select

from app.core.database import DatabaseManager
from app.lifecycle.exceptions import LifecycleNotFoundError
from app.models.evaluation import ModelEvaluation
from app.models.experiment import DatasetSplit, Experiment, ExperimentSnapshot
from app.models.explainability import ExplainabilityRun
from app.models.lifecycle import ExperimentActivityEvent, ModelVersion, ReproductionRun
from app.models.optimization import OptimizationArtifact, OptimizationRun
from app.models.training import TrainingArtifact, TrainingRun


class ExperimentTimelineService:
    """Composes a unified timeline from persisted user events & execution records without log duplication."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    def get_timeline(
        self,
        experiment_id: str,
        *,
        actor_type: str | None = None,
        event_type: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        bounded_limit = max(1, min(int(limit), 200))
        bounded_offset = max(0, int(offset))

        with self._db.session_scope() as session:
            exp = session.get(Experiment, experiment_id)
            if exp is None:
                raise LifecycleNotFoundError(f"Experiment '{experiment_id}' not found.")

            entries: list[dict[str, Any]] = [
                {
                    "timestamp": exp.created_at.isoformat(),
                    "event_type": "experiment_created",
                    "actor_type": "user",
                    "related_entity_type": "experiment",
                    "related_entity_id": exp.id,
                    "summary": f"Created experiment '{exp.name}' ({exp.problem_type}, target '{exp.target_column}').",
                    "link": f"#/experiments/{exp.id}",
                }
            ]

            for ev in session.scalars(
                select(ExperimentActivityEvent).where(
                    ExperimentActivityEvent.experiment_id == experiment_id
                )
            ).all():
                entries.append(
                    {
                        "timestamp": ev.created_at.isoformat(),
                        "event_type": ev.event_type,
                        "actor_type": ev.actor_type,
                        "related_entity_type": ev.related_entity_type,
                        "related_entity_id": ev.related_entity_id,
                        "summary": ev.summary,
                        "link": f"#/experiments/{experiment_id}",
                    }
                )

            for sp in session.scalars(
                select(DatasetSplit).where(DatasetSplit.experiment_id == experiment_id)
            ).all():
                entries.append(
                    {
                        "timestamp": sp.created_at.isoformat(),
                        "event_type": "split_manifest_created",
                        "actor_type": "user",
                        "related_entity_type": "dataset_split",
                        "related_entity_id": sp.id,
                        "summary": (
                            f"Created {sp.mode} split ({sp.strategy}): "
                            f"train={sp.train_count}, val={sp.validation_count}, test={sp.test_count}."
                        ),
                        "link": f"#/experiments/{experiment_id}",
                    }
                )

            for snap in session.scalars(
                select(ExperimentSnapshot).where(ExperimentSnapshot.experiment_id == experiment_id)
            ).all():
                entries.append(
                    {
                        "timestamp": snap.created_at.isoformat(),
                        "event_type": "configuration_snapshot_created",
                        "actor_type": "system",
                        "related_entity_type": "experiment_snapshot",
                        "related_entity_id": snap.id,
                        "summary": f"Froze immutable experiment snapshot (v{snap.experiment_version}).",
                        "link": f"#/experiments/{experiment_id}",
                    }
                )

            for tr in session.scalars(
                select(TrainingRun).where(TrainingRun.experiment_id == experiment_id)
            ).all():
                entries.append(
                    {
                        "timestamp": tr.created_at.isoformat(),
                        "event_type": "training_submitted",
                        "actor_type": "user",
                        "related_entity_type": "training_run",
                        "related_entity_id": tr.id,
                        "summary": f"Submitted training run '{tr.name}' ({tr.profile}).",
                        "link": f"#/training/{tr.id}",
                    }
                )
                if tr.completed_at is not None:
                    entries.append(
                        {
                            "timestamp": tr.completed_at.isoformat(),
                            "event_type": f"training_{tr.status}",
                            "actor_type": "system",
                            "related_entity_type": "training_run",
                            "related_entity_id": tr.id,
                            "summary": (
                                f"Training run '{tr.name}' finished with status '{tr.status}' "
                                f"({tr.completed_candidates}/{tr.total_candidates} candidates)."
                            ),
                            "link": f"#/training/{tr.id}",
                        }
                    )

            for opt in session.scalars(
                select(OptimizationRun).where(OptimizationRun.experiment_id == experiment_id)
            ).all():
                entries.append(
                    {
                        "timestamp": opt.created_at.isoformat(),
                        "event_type": "optimization_submitted",
                        "actor_type": "user",
                        "related_entity_type": "optimization_run",
                        "related_entity_id": opt.id,
                        "summary": f"Submitted optimization run '{opt.name}' ({opt.method}).",
                        "link": f"#/optimization/{opt.id}",
                    }
                )
                if opt.completed_at is not None:
                    entries.append(
                        {
                            "timestamp": opt.completed_at.isoformat(),
                            "event_type": f"optimization_{opt.status}",
                            "actor_type": "system",
                            "related_entity_type": "optimization_run",
                            "related_entity_id": opt.id,
                            "summary": (
                                f"Optimization run '{opt.name}' finished with status '{opt.status}' "
                                f"({opt.completed_trials} completed trials)."
                            ),
                            "link": f"#/optimization/{opt.id}",
                        }
                    )

            for art in session.scalars(
                select(TrainingArtifact).where(TrainingArtifact.experiment_id == experiment_id)
            ).all():
                entries.append(
                    {
                        "timestamp": art.created_at.isoformat(),
                        "event_type": "model_refitted",
                        "actor_type": "user",
                        "related_entity_type": "training_artifact",
                        "related_entity_id": art.id,
                        "summary": f"Refitted training model artifact '{art.model_id}' ({art.refit_row_count} rows).",
                        "link": f"#/training/{art.training_run_id}",
                    }
                )

            for oart in session.scalars(
                select(OptimizationArtifact).where(
                    OptimizationArtifact.experiment_id == experiment_id
                )
            ).all():
                entries.append(
                    {
                        "timestamp": oart.created_at.isoformat(),
                        "event_type": "model_refitted",
                        "actor_type": "user",
                        "related_entity_type": "optimization_artifact",
                        "related_entity_id": oart.id,
                        "summary": f"Refitted optimized model artifact '{oart.model_id}'.",
                        "link": f"#/optimization/{oart.optimization_run_id}",
                    }
                )

            for mv in session.scalars(
                select(ModelVersion).where(ModelVersion.experiment_id == experiment_id)
            ).all():
                entries.append(
                    {
                        "timestamp": mv.created_at.isoformat(),
                        "event_type": "model_registered",
                        "actor_type": "user",
                        "related_entity_type": "model_version",
                        "related_entity_id": mv.id,
                        "summary": (
                            f"Registered model version v{mv.version_number} "
                            f"({mv.model_display_name}, state={mv.lifecycle_state})."
                        ),
                        "link": "#/models",
                    }
                )

            for ev_rec in session.scalars(
                select(ModelEvaluation).where(ModelEvaluation.experiment_id == experiment_id)
            ).all():
                ts = (ev_rec.completed_at or ev_rec.created_at).isoformat()
                entries.append(
                    {
                        "timestamp": ts,
                        "event_type": f"evaluation_{ev_rec.status}",
                        "actor_type": "system",
                        "related_entity_type": "model_evaluation",
                        "related_entity_id": ev_rec.id,
                        "summary": (
                            f"Evaluation ({ev_rec.evaluation_source}) of {ev_rec.display_name}: "
                            f"{ev_rec.status}."
                        ),
                        "link": f"#/evaluations/{ev_rec.id}",
                    }
                )

            for xai in session.scalars(
                select(ExplainabilityRun).where(ExplainabilityRun.experiment_id == experiment_id)
            ).all():
                ts = (xai.completed_at or xai.created_at).isoformat()
                entries.append(
                    {
                        "timestamp": ts,
                        "event_type": f"explainability_{xai.status}",
                        "actor_type": "system",
                        "related_entity_type": "explainability_run",
                        "related_entity_id": xai.id,
                        "summary": f"Explainability run for {xai.model_display_name}: {xai.status}.",
                        "link": "#/explainability",
                    }
                )

            for rep in session.scalars(
                select(ReproductionRun).where(
                    ReproductionRun.reference_experiment_id == experiment_id
                )
            ).all():
                entries.append(
                    {
                        "timestamp": rep.created_at.isoformat(),
                        "event_type": "reproduction_requested",
                        "actor_type": "user",
                        "related_entity_type": "reproduction_run",
                        "related_entity_id": rep.id,
                        "summary": f"Requested reproduction ({rep.mode}) of {rep.reference_run_type} run.",
                        "link": f"#/experiments/{experiment_id}",
                    }
                )
                if rep.completed_at is not None:
                    entries.append(
                        {
                            "timestamp": rep.completed_at.isoformat(),
                            "event_type": "reproduction_completed",
                            "actor_type": "system",
                            "related_entity_type": "reproduction_run",
                            "related_entity_id": rep.id,
                            "summary": (
                                f"Reproduction finished: status={rep.status}, "
                                f"verification={rep.verification_status}."
                            ),
                            "link": f"#/experiments/{experiment_id}",
                        }
                    )

        if actor_type:
            entries = [e for e in entries if e["actor_type"] == actor_type]
        if event_type:
            entries = [e for e in entries if e["event_type"] == event_type]

        entries.sort(key=lambda e: e["timestamp"], reverse=True)
        total = len(entries)
        page = entries[bounded_offset : bounded_offset + bounded_limit]
        return {
            "experiment_id": experiment_id,
            "items": page,
            "total": total,
            "limit": bounded_limit,
            "offset": bounded_offset,
        }
