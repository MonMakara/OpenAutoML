"""Tolerance-aware reproducibility verification between reference & reproduced runs (Step 16 / AML-120)."""

import json
import math
from typing import Any

from sqlalchemy import select

from app.core.database import DatabaseManager
from app.lifecycle.environment import (
    EnvironmentSnapshotService,
    collect_runtime_environment,
    compare_environment_payloads,
)
from app.lifecycle.exceptions import LifecycleNotFoundError
from app.models.dataset import utc_now
from app.models.lifecycle import ReproductionRun
from app.models.optimization import OptimizationRun
from app.models.training import TrainingCandidate, TrainingRun

DEFAULT_METRIC_ABS_TOLERANCE = 1e-4
DEFAULT_FOLD_ABS_TOLERANCE = 1e-3

REPRODUCIBILITY_LIMITATIONS_DISCLOSURE = (
    "Exact bit-for-bit numerical reproducibility cannot be guaranteed across different operating "
    "systems, CPU architectures, BLAS/numerical library versions, parallel thread schedules, "
    "nondeterministic estimators, or adaptive optimization samplers. A difference in serialized "
    "artifact SHA-256 checksums does not necessarily indicate a difference in predictive metrics."
)


def _compare_metric_value(
    ref_val: float | None, rep_val: float | None, tol: float
) -> dict[str, Any]:
    if (
        ref_val is None
        or rep_val is None
        or not (math.isfinite(ref_val) and math.isfinite(rep_val))
    ):
        return {
            "reference": ref_val,
            "reproduced": rep_val,
            "abs_delta": None,
            "within_tolerance": False,
            "comparable": False,
        }
    delta = abs(float(rep_val) - float(ref_val))
    return {
        "reference": round(float(ref_val), 8),
        "reproduced": round(float(rep_val), 8),
        "abs_delta": round(delta, 8),
        "within_tolerance": delta <= tol,
        "comparable": True,
    }


class ReproductionVerificationService:
    """Compares a completed reproduction run against its reference run using explicit tolerances."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager
        self._env_svc = EnvironmentSnapshotService(db_manager)

    def verify_reproduction(
        self,
        reproduction_id: str,
        *,
        metric_abs_tolerance: float = DEFAULT_METRIC_ABS_TOLERANCE,
        fold_abs_tolerance: float = DEFAULT_FOLD_ABS_TOLERANCE,
    ) -> dict[str, Any]:
        tol_m = max(0.0, float(metric_abs_tolerance))
        tol_f = max(0.0, float(fold_abs_tolerance))

        with self._db.session_scope() as session:
            rep = session.get(ReproductionRun, reproduction_id)
            if rep is None:
                raise LifecycleNotFoundError(f"Reproduction run '{reproduction_id}' not found.")

            manifest = json.loads(rep.manifest_json) if rep.manifest_json else {}
            ref_env = manifest.get("environment_snapshot")
            rep_env = self._env_svc.get_latest_for_entity(
                "reproduction", rep.id
            ) or collect_runtime_environment(random_state=manifest.get("random_state"))
            env_cmp = compare_environment_payloads(ref_env, rep_env)

            if rep.status == "blocked":
                return {
                    "reproduction_id": rep.id,
                    "verification_status": rep.verification_status,
                    "environment_comparison": env_cmp,
                    "disclosure": REPRODUCIBILITY_LIMITATIONS_DISCLOSURE,
                }

            if not rep.reproduced_run_id:
                return {
                    "reproduction_id": rep.id,
                    "verification_status": "unable_to_verify",
                    "reason": "No reproduced run ID recorded yet.",
                    "environment_comparison": env_cmp,
                    "disclosure": REPRODUCIBILITY_LIMITATIONS_DISCLOSURE,
                }

            if rep.reference_run_type == "training":
                ref_run = session.get(TrainingRun, rep.reference_run_id)
                new_run = session.get(TrainingRun, rep.reproduced_run_id)
                if ref_run is None or new_run is None:
                    status = "unable_to_verify"
                    comparison = {"reason": "Reference or reproduced training run record missing."}
                elif new_run.status not in ("completed", "partially_completed"):
                    status = (
                        "pending"
                        if new_run.status in ("pending", "running")
                        else "unable_to_verify"
                    )
                    comparison = {"reproduced_run_status": new_run.status}
                else:
                    ref_cands = {
                        c.model_id: c
                        for c in session.scalars(
                            select(TrainingCandidate).where(
                                TrainingCandidate.training_run_id == ref_run.id
                            )
                        ).all()
                    }
                    new_cands = list(
                        session.scalars(
                            select(TrainingCandidate).where(
                                TrainingCandidate.training_run_id == new_run.id
                            )
                        ).all()
                    )
                    candidate_diffs: list[dict[str, Any]] = []
                    all_within = True
                    any_compared = False

                    for nc in new_cands:
                        rc = ref_cands.get(nc.model_id)
                        if rc is None:
                            continue
                        any_compared = True
                        m_cmp = _compare_metric_value(
                            rc.primary_metric_value, nc.primary_metric_value, tol_m
                        )
                        if not m_cmp["within_tolerance"]:
                            all_within = False

                        # Compare fold-level scores too (do not rely only on one rounded mean!)
                        ref_folds = json.loads(rc.fold_results_json) if rc.fold_results_json else []
                        new_folds = json.loads(nc.fold_results_json) if nc.fold_results_json else []
                        fold_diffs: list[dict[str, Any]] = []
                        for rf, nf in zip(ref_folds, new_folds, strict=False):
                            r_score = rf.get("primary_metric_value") or (
                                rf.get("metrics") or {}
                            ).get(rc.primary_metric_name)
                            n_score = nf.get("primary_metric_value") or (
                                nf.get("metrics") or {}
                            ).get(nc.primary_metric_name)
                            f_cmp = _compare_metric_value(r_score, n_score, tol_f)
                            if f_cmp["comparable"] and not f_cmp["within_tolerance"]:
                                all_within = False
                            fold_diffs.append({"fold": rf.get("fold"), **f_cmp})

                        candidate_diffs.append(
                            {
                                "model_id": nc.model_id,
                                "primary_metric": nc.primary_metric_name,
                                "primary_metric_comparison": m_cmp,
                                "fold_comparisons": fold_diffs,
                            }
                        )

                    dataset_match = ref_run.dataset_checksum == new_run.dataset_checksum
                    split_match = ref_run.split_id == new_run.split_id
                    if not dataset_match:
                        status = "missing_source_data"
                    elif not any_compared:
                        status = "unable_to_verify"
                    elif all_within and split_match:
                        status = "numerically_consistent"
                    elif env_cmp["comparable"] and not env_cmp["identical"]:
                        status = "environment_mismatch"
                    else:
                        status = "different_numerical_results"

                    comparison = {
                        "dataset_checksum_match": dataset_match,
                        "split_id_match": split_match,
                        "tolerances": {
                            "metric_abs_tolerance": tol_m,
                            "fold_abs_tolerance": tol_f,
                        },
                        "candidate_comparisons": candidate_diffs,
                        "environment_comparison": env_cmp,
                        "disclosure": REPRODUCIBILITY_LIMITATIONS_DISCLOSURE,
                    }
                    rep.status = "completed"
                    rep.completed_at = rep.completed_at or utc_now()
            else:
                ref_opt = session.get(OptimizationRun, rep.reference_run_id)
                new_opt = session.get(OptimizationRun, rep.reproduced_run_id)
                if ref_opt is None or new_opt is None:
                    status = "unable_to_verify"
                    comparison = {"reason": "Reference or reproduced optimization run missing."}
                elif new_opt.status not in ("completed", "partially_completed"):
                    status = (
                        "pending"
                        if new_opt.status in ("pending", "running")
                        else "unable_to_verify"
                    )
                    comparison = {"reproduced_run_status": new_opt.status}
                else:
                    score_cmp = _compare_metric_value(ref_opt.best_score, new_opt.best_score, tol_m)
                    dataset_match = ref_opt.dataset_checksum == new_opt.dataset_checksum
                    split_match = ref_opt.split_id == new_opt.split_id
                    if not dataset_match:
                        status = "missing_source_data"
                    elif score_cmp["comparable"] and score_cmp["within_tolerance"] and split_match:
                        status = "numerically_consistent"
                    elif ref_opt.method == "optuna_tpe":
                        status = "configuration_reproduced"
                    elif env_cmp["comparable"] and not env_cmp["identical"]:
                        status = "environment_mismatch"
                    else:
                        status = "different_numerical_results"

                    comparison = {
                        "dataset_checksum_match": dataset_match,
                        "split_id_match": split_match,
                        "method": ref_opt.method,
                        "best_score_comparison": score_cmp,
                        "tolerances": {"metric_abs_tolerance": tol_m},
                        "environment_comparison": env_cmp,
                        "disclosure": REPRODUCIBILITY_LIMITATIONS_DISCLOSURE,
                    }
                    rep.status = "completed"
                    rep.completed_at = rep.completed_at or utc_now()

            rep.verification_status = status
            rep.comparison_json = json.dumps(comparison, allow_nan=False)
            return {
                "reproduction_id": rep.id,
                "status": rep.status,
                "verification_status": status,
                "comparison": comparison,
            }
