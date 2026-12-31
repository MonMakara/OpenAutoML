"""Bounded forward & backward artifact lineage provenance graph (Step 12 / AML-120)."""

from typing import Any

from sqlalchemy import select

from app.core.database import DatabaseManager
from app.lifecycle.exceptions import LifecycleNotFoundError
from app.models.dataset import Dataset
from app.models.evaluation import ModelEvaluation
from app.models.experiment import DatasetSplit, Experiment, ExperimentSnapshot
from app.models.explainability import ExplainabilityRun
from app.models.lifecycle import (
    DatasetVersion,
    ModelVersion,
    RegisteredModel,
    ReproductionRun,
)
from app.models.optimization import OptimizationArtifact, OptimizationRun, OptimizationTrial
from app.models.preprocessing import PreprocessingConfiguration
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun

MAX_LINEAGE_NODES = 150

STAGE_ORDER: dict[str, int] = {
    "dataset": 0,
    "dataset_version": 1,
    "preprocessing_configuration": 2,
    "experiment": 3,
    "experiment_snapshot": 4,
    "dataset_split": 5,
    "training_run": 6,
    "optimization_run": 6,
    "training_candidate": 7,
    "optimization_trial": 7,
    "training_artifact": 8,
    "optimization_artifact": 8,
    "model_version": 9,
    "model_evaluation": 10,
    "explainability_run": 10,
    "reproduction_run": 11,
}


class _LineageBuilder:
    def __init__(self, max_nodes: int = MAX_LINEAGE_NODES) -> None:
        self._max_nodes = max(10, min(int(max_nodes), MAX_LINEAGE_NODES))
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: set[tuple[str, str, str]] = set()
        self.missing_references: list[dict[str, Any]] = []
        self.truncated = False

    def add_node(
        self,
        entity_type: str,
        entity_id: str,
        *,
        label: str,
        status: str = "verified",
        route: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        node_id = f"{entity_type}:{entity_id}"
        if node_id in self.nodes:
            return node_id
        if len(self.nodes) >= self._max_nodes:
            self.truncated = True
            return node_id
        self.nodes[node_id] = {
            "node_id": node_id,
            "entity_type": entity_type,
            "entity_id": entity_id,
            "label": label,
            "status": status,
            "stage_order": STAGE_ORDER.get(entity_type, 99),
            "route": route,
            "metadata": metadata or {},
        }
        if status == "missing":
            self.missing_references.append(
                {"entity_type": entity_type, "entity_id": entity_id, "label": label}
            )
        return node_id

    def add_edge(self, source_node_id: str, target_node_id: str, relation: str) -> None:
        if source_node_id == target_node_id:
            return
        if source_node_id in self.nodes and target_node_id in self.nodes:
            self.edges.add((source_node_id, target_node_id, relation))

    def build(self, *, root_type: str, root_id: str) -> dict[str, Any]:
        ordered_nodes = sorted(
            self.nodes.values(), key=lambda n: (n["stage_order"], n["entity_type"], n["entity_id"])
        )
        ordered_edges = [
            {"source": s, "target": t, "relation": r} for s, t, r in sorted(self.edges)
        ]
        return {
            "root": {"entity_type": root_type, "entity_id": root_id},
            "node_count": len(ordered_nodes),
            "edge_count": len(ordered_edges),
            "truncated": self.truncated,
            "missing_references": self.missing_references,
            "nodes": ordered_nodes,
            "edges": ordered_edges,
        }


class ArtifactLineageService:
    """Traces verified forward and backward lineage without fabricating missing provenance."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    def _add_dataset_and_version(
        self, session: Any, b: _LineageBuilder, dataset_id: str | None, version_id: str | None
    ) -> str | None:
        ds_node = None
        if dataset_id:
            ds = session.get(Dataset, dataset_id)
            if ds is not None:
                ds_node = b.add_node(
                    "dataset",
                    ds.id,
                    label=f"Dataset: {ds.display_name}",
                    route=f"#/datasets/{ds.id}",
                    metadata={"checksum": ds.sha256_checksum[:12], "rows": ds.row_count},
                )
            else:
                ds_node = b.add_node(
                    "dataset", dataset_id, label="Missing Dataset", status="missing"
                )
        if version_id:
            ver = session.get(DatasetVersion, version_id)
            if ver is not None:
                ver_node = b.add_node(
                    "dataset_version",
                    ver.id,
                    label=f"Dataset v{ver.version_number}",
                    route=f"#/datasets/{ver.dataset_id}",
                    metadata={
                        "version_number": ver.version_number,
                        "checksum": ver.sha256_checksum[:12],
                    },
                )
            else:
                ver_node = b.add_node(
                    "dataset_version", version_id, label="Missing Dataset Version", status="missing"
                )
            if ds_node:
                b.add_edge(ds_node, ver_node, "has_version")
            return ver_node
        return ds_node

    def get_experiment_lineage(
        self, experiment_id: str, *, max_nodes: int = MAX_LINEAGE_NODES
    ) -> dict[str, Any]:
        with self._db.session_scope() as session:
            exp = session.get(Experiment, experiment_id)
            if exp is None:
                raise LifecycleNotFoundError(f"Experiment '{experiment_id}' not found.")

            b = _LineageBuilder(max_nodes=max_nodes)
            data_node = self._add_dataset_and_version(
                session, b, exp.dataset_id, exp.dataset_version_id
            )
            exp_node = b.add_node(
                "experiment",
                exp.id,
                label=f"Experiment: {exp.name} (v{exp.version})",
                route=f"#/experiments/{exp.id}",
                metadata={"problem_type": exp.problem_type, "target": exp.target_column},
            )
            if data_node:
                b.add_edge(data_node, exp_node, "used_by")

            if exp.preprocessing_config_id:
                prep = session.get(PreprocessingConfiguration, exp.preprocessing_config_id)
                if prep is not None:
                    p_node = b.add_node(
                        "preprocessing_configuration",
                        prep.id,
                        label=f"Preprocessing: {prep.name} (v{prep.version})",
                        route=f"#/datasets/{prep.dataset_id}/preprocessing",
                    )
                else:
                    p_node = b.add_node(
                        "preprocessing_configuration",
                        exp.preprocessing_config_id,
                        label="Missing Preprocessing Config",
                        status="missing",
                    )
                b.add_edge(p_node, exp_node, "configured_in")

            for snap in session.scalars(
                select(ExperimentSnapshot)
                .where(ExperimentSnapshot.experiment_id == experiment_id)
                .limit(20)
            ).all():
                sn = b.add_node(
                    "experiment_snapshot",
                    snap.id,
                    label=f"Snapshot v{snap.experiment_version}",
                    route=f"#/experiments/{exp.id}",
                    metadata={"sha256": snap.snapshot_sha256[:12]},
                )
                b.add_edge(exp_node, sn, "froze_snapshot")

            for sp in session.scalars(
                select(DatasetSplit).where(DatasetSplit.experiment_id == experiment_id).limit(15)
            ).all():
                sp_node = b.add_node(
                    "dataset_split",
                    sp.id,
                    label=f"Split ({sp.strategy})",
                    route=f"#/experiments/{exp.id}",
                    metadata={
                        "train": sp.train_count,
                        "val": sp.validation_count,
                        "test": sp.test_count,
                    },
                )
                b.add_edge(exp_node, sp_node, "generated_split")

            for tr in session.scalars(
                select(TrainingRun).where(TrainingRun.experiment_id == experiment_id).limit(20)
            ).all():
                tr_node = b.add_node(
                    "training_run",
                    tr.id,
                    label=f"Training: {tr.name} ({tr.status})",
                    route=f"#/training/{tr.id}",
                )
                b.add_edge(exp_node, tr_node, "executed_training")
                if tr.split_id and f"dataset_split:{tr.split_id}" in b.nodes:
                    b.add_edge(f"dataset_split:{tr.split_id}", tr_node, "split_used")

            for opt in session.scalars(
                select(OptimizationRun)
                .where(OptimizationRun.experiment_id == experiment_id)
                .limit(20)
            ).all():
                opt_node = b.add_node(
                    "optimization_run",
                    opt.id,
                    label=f"Optimization: {opt.name} ({opt.status})",
                    route=f"#/optimization/{opt.id}",
                )
                b.add_edge(exp_node, opt_node, "executed_optimization")

            for art in session.scalars(
                select(TrainingArtifact)
                .where(TrainingArtifact.experiment_id == experiment_id)
                .limit(20)
            ).all():
                a_node = b.add_node(
                    "training_artifact",
                    art.id,
                    label=f"Artifact: {art.model_id}",
                    route=f"#/training/{art.training_run_id}",
                    metadata={"sha256": art.sha256_checksum[:12]},
                )
                if f"training_run:{art.training_run_id}" in b.nodes:
                    b.add_edge(f"training_run:{art.training_run_id}", a_node, "produced_artifact")

            for oart in session.scalars(
                select(OptimizationArtifact)
                .where(OptimizationArtifact.experiment_id == experiment_id)
                .limit(20)
            ).all():
                oa_node = b.add_node(
                    "optimization_artifact",
                    oart.id,
                    label=f"Opt Artifact: {oart.model_id}",
                    route=f"#/optimization/{oart.optimization_run_id}",
                    metadata={"sha256": oart.sha256_checksum[:12]},
                )
                if f"optimization_run:{oart.optimization_run_id}" in b.nodes:
                    b.add_edge(
                        f"optimization_run:{oart.optimization_run_id}", oa_node, "produced_artifact"
                    )

            for mv in session.scalars(
                select(ModelVersion).where(ModelVersion.experiment_id == experiment_id).limit(20)
            ).all():
                reg = session.get(RegisteredModel, mv.registered_model_id)
                mv_node = b.add_node(
                    "model_version",
                    mv.id,
                    label=f"{reg.name if reg else 'Model'} v{mv.version_number} ({mv.lifecycle_state})",
                    route="#/models",
                )
                art_key = f"{mv.artifact_source}_artifact:{mv.artifact_id}"
                if art_key in b.nodes:
                    b.add_edge(art_key, mv_node, "registered_as")
                else:
                    b.add_edge(exp_node, mv_node, "registered_as")

            for ev in session.scalars(
                select(ModelEvaluation)
                .where(ModelEvaluation.experiment_id == experiment_id)
                .limit(20)
            ).all():
                ev_node = b.add_node(
                    "model_evaluation",
                    ev.id,
                    label=f"Evaluation ({ev.evaluation_source}): {ev.primary_metric}={ev.primary_metric_value}",
                    route=f"#/evaluations/{ev.id}",
                )
                if ev.artifact_id and ev.artifact_source:
                    ak = f"{ev.artifact_source}_artifact:{ev.artifact_id}"
                    if ak in b.nodes:
                        b.add_edge(ak, ev_node, "evaluated_by")
                        continue
                b.add_edge(exp_node, ev_node, "evaluated_by")

            for xai in session.scalars(
                select(ExplainabilityRun)
                .where(ExplainabilityRun.experiment_id == experiment_id)
                .limit(20)
            ).all():
                xn = b.add_node(
                    "explainability_run",
                    xai.id,
                    label=f"Explainability: {xai.model_display_name} ({xai.status})",
                    route="#/explainability",
                )
                ak = f"{xai.artifact_source}_artifact:{xai.artifact_id}"
                if ak in b.nodes:
                    b.add_edge(ak, xn, "explained_by")
                else:
                    b.add_edge(exp_node, xn, "explained_by")

            for rep in session.scalars(
                select(ReproductionRun)
                .where(ReproductionRun.reference_experiment_id == experiment_id)
                .limit(15)
            ).all():
                rn = b.add_node(
                    "reproduction_run",
                    rep.id,
                    label=f"Reproduction ({rep.verification_status})",
                    route=f"#/experiments/{exp.id}",
                )
                ref_key = f"{rep.reference_run_type}_run:{rep.reference_run_id}"
                if ref_key in b.nodes:
                    b.add_edge(ref_key, rn, "reproduced_by")
                else:
                    b.add_edge(exp_node, rn, "reproduced_by")

            return b.build(root_type="experiment", root_id=experiment_id)

    def get_model_version_lineage(
        self, version_id: str, *, max_nodes: int = MAX_LINEAGE_NODES
    ) -> dict[str, Any]:
        """Trace full backward upstream provenance and downstream eval/XAI for one ModelVersion."""
        with self._db.session_scope() as session:
            mv = session.get(ModelVersion, version_id)
            if mv is None:
                raise LifecycleNotFoundError(f"Model version '{version_id}' not found.")
            reg = session.get(RegisteredModel, mv.registered_model_id)

            b = _LineageBuilder(max_nodes=max_nodes)
            data_node = self._add_dataset_and_version(
                session, b, mv.dataset_id, mv.dataset_version_id
            )
            prev = data_node

            if mv.experiment_id:
                exp = session.get(Experiment, mv.experiment_id)
                if exp is not None:
                    if exp.preprocessing_config_id:
                        prep = session.get(PreprocessingConfiguration, exp.preprocessing_config_id)
                        p_node = (
                            b.add_node(
                                "preprocessing_configuration",
                                prep.id,
                                label=f"Preprocessing: {prep.name} (v{prep.version})",
                                route=f"#/datasets/{prep.dataset_id}/preprocessing",
                            )
                            if prep
                            else b.add_node(
                                "preprocessing_configuration",
                                exp.preprocessing_config_id,
                                label="Missing Preprocessing Config",
                                status="missing",
                            )
                        )
                        if prev:
                            b.add_edge(prev, p_node, "preprocessed_by")
                        prev = p_node
                    exp_node = b.add_node(
                        "experiment",
                        exp.id,
                        label=f"Experiment: {exp.name}",
                        route=f"#/experiments/{exp.id}",
                    )
                else:
                    exp_node = b.add_node(
                        "experiment", mv.experiment_id, label="Missing Experiment", status="missing"
                    )
                if prev:
                    b.add_edge(prev, exp_node, "configured_in")
                prev = exp_node

            if mv.snapshot_id:
                snap = session.get(ExperimentSnapshot, mv.snapshot_id)
                sn_node = (
                    b.add_node(
                        "experiment_snapshot",
                        snap.id,
                        label=f"Snapshot v{snap.experiment_version}",
                    )
                    if snap
                    else b.add_node(
                        "experiment_snapshot",
                        mv.snapshot_id,
                        label="Missing Snapshot",
                        status="missing",
                    )
                )
                if prev:
                    b.add_edge(prev, sn_node, "froze_snapshot")
                prev = sn_node

            if mv.split_id:
                sp = session.get(DatasetSplit, mv.split_id)
                sp_node = (
                    b.add_node(
                        "dataset_split",
                        sp.id,
                        label=f"Split ({sp.strategy}: {sp.train_count}/{sp.validation_count}/{sp.test_count})",
                    )
                    if sp
                    else b.add_node(
                        "dataset_split",
                        mv.split_id,
                        label="Missing Split Manifest",
                        status="missing",
                    )
                )
                if prev:
                    b.add_edge(prev, sp_node, "split_manifest")
                prev = sp_node

            if mv.training_run_id:
                tr = session.get(TrainingRun, mv.training_run_id)
                tr_node = (
                    b.add_node(
                        "training_run",
                        tr.id,
                        label=f"Training Run: {tr.name}",
                        route=f"#/training/{tr.id}",
                    )
                    if tr
                    else b.add_node(
                        "training_run",
                        mv.training_run_id,
                        label="Missing Training Run",
                        status="missing",
                    )
                )
                if prev:
                    b.add_edge(prev, tr_node, "trained_in")
                prev = tr_node
                if mv.candidate_or_trial_id:
                    cand = session.get(TrainingCandidate, mv.candidate_or_trial_id)
                    c_node = (
                        b.add_node(
                            "training_candidate",
                            cand.id,
                            label=f"Candidate: {cand.label}",
                        )
                        if cand
                        else b.add_node(
                            "training_candidate",
                            mv.candidate_or_trial_id,
                            label="Missing Candidate",
                            status="missing",
                        )
                    )
                    b.add_edge(prev, c_node, "selected_candidate")
                    prev = c_node
            elif mv.optimization_run_id:
                opt = session.get(OptimizationRun, mv.optimization_run_id)
                o_node = (
                    b.add_node(
                        "optimization_run",
                        opt.id,
                        label=f"Optimization Run: {opt.name}",
                        route=f"#/optimization/{opt.id}",
                    )
                    if opt
                    else b.add_node(
                        "optimization_run",
                        mv.optimization_run_id,
                        label="Missing Optimization Run",
                        status="missing",
                    )
                )
                if prev:
                    b.add_edge(prev, o_node, "optimized_in")
                prev = o_node
                if mv.candidate_or_trial_id:
                    trial = session.get(OptimizationTrial, mv.candidate_or_trial_id)
                    t_node = (
                        b.add_node(
                            "optimization_trial",
                            trial.id,
                            label=f"Trial #{trial.trial_number} ({trial.display_name})",
                        )
                        if trial
                        else b.add_node(
                            "optimization_trial",
                            mv.candidate_or_trial_id,
                            label="Missing Trial",
                            status="missing",
                        )
                    )
                    b.add_edge(prev, t_node, "selected_trial")
                    prev = t_node

            art_entity_type = f"{mv.artifact_source}_artifact"
            art_obj = (
                session.get(TrainingArtifact, mv.artifact_id)
                if mv.artifact_source == "training"
                else session.get(OptimizationArtifact, mv.artifact_id)
            )
            art_node = (
                b.add_node(
                    art_entity_type,
                    mv.artifact_id,
                    label=f"Artifact: {mv.model_display_name}",
                    metadata={"sha256": mv.artifact_checksum[:12]},
                )
                if art_obj is not None
                else b.add_node(
                    art_entity_type,
                    mv.artifact_id,
                    label="Missing Model Artifact",
                    status="missing",
                )
            )
            if prev:
                b.add_edge(prev, art_node, "refitted_artifact")

            mv_node = b.add_node(
                "model_version",
                mv.id,
                label=f"{reg.name if reg else 'Model'} v{mv.version_number} ({mv.lifecycle_state})",
                route="#/models",
            )
            b.add_edge(art_node, mv_node, "registered_as")

            for ev in session.scalars(
                select(ModelEvaluation)
                .where(ModelEvaluation.artifact_id == mv.artifact_id)
                .limit(15)
            ).all():
                ev_node = b.add_node(
                    "model_evaluation",
                    ev.id,
                    label=f"Evaluation ({ev.evaluation_source})",
                    route=f"#/evaluations/{ev.id}",
                )
                b.add_edge(mv_node, ev_node, "evaluated_by")

            for xai in session.scalars(
                select(ExplainabilityRun)
                .where(ExplainabilityRun.artifact_id == mv.artifact_id)
                .limit(15)
            ).all():
                xn = b.add_node(
                    "explainability_run",
                    xai.id,
                    label=f"Explainability ({xai.status})",
                    route="#/explainability",
                )
                b.add_edge(mv_node, xn, "explained_by")

            return b.build(root_type="model_version", root_id=version_id)
