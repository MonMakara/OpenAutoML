import { useEffect, useState } from "react";

import {
  fetchHeldOutTestUsage,
  submitModelEvaluation,
} from "../../services/evaluationApi.js";
import { fetchOptimizationRun, listOptimizationRuns } from "../../services/optimizationApi.js";
import { fetchTrainingRun, listTrainingRuns } from "../../services/trainingApi.js";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import "../optimization/optimization.css";
import "../training/training.css";
import "./evaluation.css";

const DEFAULT_API = {
  listTrainingRuns,
  fetchTrainingRun,
  listOptimizationRuns,
  fetchOptimizationRun,
  fetchHeldOutTestUsage,
  submitModelEvaluation,
};

function FinalEvaluationReviewPage({
  initialArtifactId = null,
  api = DEFAULT_API,
  onEvaluationCreated = null,
}) {
  const [artifacts, setArtifacts] = useState([]);
  const [selectedKey, setSelectedKey] = useState("");
  const [evalSource, setEvalSource] = useState("held_out_test");
  const [evalName, setEvalName] = useState("");
  const [lockedThreshold, setLockedThreshold] = useState("");
  const [confirmed, setConfirmed] = useState(false);
  const [testUsage, setTestUsage] = useState(null);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    async function loadArtifacts() {
      setLoading(true);
      setError("");
      try {
        const [trList, optList] = await Promise.all([
          api.listTrainingRuns({ limit: 30, offset: 0, signal: controller.signal }),
          api.listOptimizationRuns({ limit: 30, offset: 0, signal: controller.signal }),
        ]);
        const trDetails = await Promise.all(
          (trList?.items || []).slice(0, 15).map((r) =>
            api.fetchTrainingRun(r.id, { signal: controller.signal }).catch(() => null)
          )
        );
        const optDetails = await Promise.all(
          (optList?.items || []).slice(0, 15).map((r) =>
            api.fetchOptimizationRun(r.id, { signal: controller.signal }).catch(() => null)
          )
        );
        if (controller.signal.aborted) return;

        const collected = [];
        trDetails.filter(Boolean).forEach((run) => {
          (run.artifacts || []).forEach((art) => {
            collected.push({
              key: `training:${art.id}`,
              artifact_id: art.id,
              artifact_source: "training",
              run_name: run.name,
              problem_type: run.problem_type,
              primary_metric: run.primary_metric,
              dataset_id: art.dataset_id,
              split_id: art.split_id,
              experiment_id: art.experiment_id,
              model_id: art.model_id,
              refit_partitions_used: art.refit_partitions_used || [],
              refit_row_count: art.refit_row_count,
              held_out_test_row_count: art.held_out_test_row_count,
              sha256_checksum: art.sha256_checksum,
            });
          });
        });
        optDetails.filter(Boolean).forEach((run) => {
          (run.artifacts || []).forEach((art) => {
            collected.push({
              key: `optimization:${art.id}`,
              artifact_id: art.id,
              artifact_source: "optimization",
              run_name: run.name,
              problem_type: run.problem_type,
              primary_metric: run.primary_metric,
              dataset_id: art.dataset_id,
              split_id: art.split_id,
              experiment_id: art.experiment_id,
              model_id: art.model_id,
              refit_partitions_used: art.refit_partitions_used || [],
              refit_row_count: art.refit_row_count,
              held_out_test_row_count: art.held_out_test_row_count,
              sha256_checksum: art.sha256_checksum,
            });
          });
        });

        setArtifacts(collected);
        if (collected.length > 0) {
          const match = initialArtifactId
            ? collected.find((a) => a.artifact_id === initialArtifactId)
            : null;
          setSelectedKey((match || collected[0]).key);
        }
      } catch (err) {
        if (err.name !== "AbortError") setError(err.message || "Failed to load refitted artifacts.");
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    loadArtifacts();
    return () => controller.abort();
  }, [api, initialArtifactId]);

  const selectedArtifact = artifacts.find((a) => a.key === selectedKey) || null;

  useEffect(() => {
    if (!selectedArtifact || evalSource !== "held_out_test") {
      setTestUsage(null);
      return undefined;
    }
    const controller = new AbortController();
    api
      .fetchHeldOutTestUsage(selectedArtifact.dataset_id, selectedArtifact.split_id, {
        signal: controller.signal,
      })
      .then((res) => {
        if (!controller.signal.aborted) setTestUsage(res);
      })
      .catch(() => {
        if (!controller.signal.aborted) setTestUsage(null);
      });
    return () => controller.abort();
  }, [api, evalSource, selectedArtifact]);

  const isBinary = selectedArtifact?.problem_type === "binary_classification";
  const needsConfirmation = evalSource === "held_out_test";

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!selectedArtifact) return;
    if (needsConfirmation && !confirmed) {
      setError("You must explicitly confirm before opening final held-out test performance.");
      return;
    }
    setSubmitting(true);
    setError("");
    try {
      const payload = {
        name: evalName.trim() || undefined,
        artifact_id: selectedArtifact.artifact_id,
        artifact_source: selectedArtifact.artifact_source,
        evaluation_source: evalSource,
        confirmed_final_evaluation: needsConfirmation ? confirmed : false,
      };
      if (isBinary && lockedThreshold.trim() !== "") {
        payload.decision_threshold = Number.parseFloat(lockedThreshold);
        payload.threshold_score_type = "probability";
      }
      const created = await api.submitModelEvaluation(payload);
      if (onEvaluationCreated) {
        onEvaluationCreated(created);
      } else {
        window.location.hash = `#/evaluations/${encodeURIComponent(created.id)}`;
      }
    } catch (err) {
      setError(err.message || "Failed to start model evaluation.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <main>
      <header className="app-header">
        <div>
          <h1 className="app-title">Controlled Final Evaluation Review</h1>
          <p className="app-subtitle">
            Review the locked refitted pipeline artifact, verify held-out test reuse history, and
            explicitly confirm before evaluating on held-out test data.
          </p>
        </div>
        <div className="eda-header-actions">
          <a href="#/evaluations/compare" className="btn btn-secondary btn-sm">
            Compare Models
          </a>
          <a href="#/evaluations" className="btn btn-secondary btn-sm">
            Evaluation History
          </a>
          <a href="#/training" className="btn btn-secondary btn-sm">
            Back to Development
          </a>
        </div>
      </header>

      {error && (
        <div className="alert-error" role="alert">
          {error}
        </div>
      )}

      {loading ? (
        <section className="card">
          <p className="muted">Loading refitted internal model artifacts…</p>
        </section>
      ) : artifacts.length === 0 ? (
        <section className="card">
          <p className="muted">
            No refitted model artifacts found yet. Complete a{" "}
            <a href="#/training/new">Training Run</a> or{" "}
            <a href="#/optimization/new">Optimization Run</a> and refit the selected model on
            development data first.
          </p>
        </section>
      ) : (
        <form className="stack" onSubmit={handleSubmit}>
          <section className="card stack">
            <h2>1. Select Locked Refitted Model Artifact</h2>
            <div className="eda-controls">
              <div className="eda-control-group">
                <label htmlFor="final-artifact-select">Refitted Model Artifact</label>
                <select
                  id="final-artifact-select"
                  value={selectedKey}
                  onChange={(e) => {
                    setSelectedKey(e.target.value);
                    setConfirmed(false);
                  }}
                >
                  {artifacts.map((a) => (
                    <option key={a.key} value={a.key}>
                      [{a.artifact_source}] {a.model_id} — {a.run_name} ({a.problem_type.replaceAll("_", " ")})
                    </option>
                  ))}
                </select>
              </div>
              <div className="eda-control-group">
                <label htmlFor="final-source-select">Evaluation Source</label>
                <select
                  id="final-source-select"
                  value={evalSource}
                  onChange={(e) => {
                    setEvalSource(e.target.value);
                    setConfirmed(false);
                  }}
                >
                  <option value="held_out_test">Held-Out Test Partition (Final Immutable)</option>
                  <option value="validation_partition">Independent Validation Partition</option>
                  <option value="training_diagnostics">Training Data (Diagnostics Only)</option>
                </select>
              </div>
              <div className="eda-control-group">
                <label htmlFor="final-eval-name">Evaluation Label (Optional)</label>
                <input
                  id="final-eval-name"
                  type="text"
                  maxLength={140}
                  placeholder="e.g., Final Held-Out Evaluation v1"
                  value={evalName}
                  onChange={(e) => setEvalName(e.target.value)}
                />
              </div>
            </div>

            {selectedArtifact && (
              <div className="eda-note-box">
                <strong>Algorithm:</strong> {selectedArtifact.model_id} ·{" "}
                <strong>Refit Partitions:</strong>{" "}
                {selectedArtifact.refit_partitions_used.join(" + ")} (
                {selectedArtifact.refit_row_count} dev rows) ·{" "}
                <strong>Held-Out Test Size:</strong> {selectedArtifact.held_out_test_row_count} rows ·{" "}
                <strong>Artifact SHA-256:</strong>{" "}
                <code>{String(selectedArtifact.sha256_checksum || "").slice(0, 12)}…</code>
              </div>
            )}

            {isBinary && (
              <div className="eda-control-group" style={{ maxWidth: "360px" }}>
                <label htmlFor="final-locked-threshold">
                  Pre-Frozen Development Probability Threshold (Optional, 0.0 – 1.0)
                </label>
                <input
                  id="final-locked-threshold"
                  type="number"
                  step="0.01"
                  min="0"
                  max="1"
                  placeholder="Default 0.50"
                  value={lockedThreshold}
                  onChange={(e) => setLockedThreshold(e.target.value)}
                />
              </div>
            )}
          </section>

          {needsConfirmation && (
            <section className="eval-confirm-box">
              <h2 style={{ margin: 0 }}>2. Final Held-Out Test Governance &amp; Confirmation</h2>
              <p style={{ margin: 0 }}>
                The held-out test set is intended to estimate performance after model development
                decisions have been finalized. Repeatedly changing model configurations based on
                test results can make those results optimistically biased.
              </p>

              {testUsage?.previously_evaluated ? (
                <div className="eda-warning-box" role="alert">
                  <strong>Prior Test Usage Detected ({testUsage.prior_evaluation_count}x):</strong>{" "}
                  {testUsage.warning}
                </div>
              ) : (
                <div className="eda-note-box">
                  <strong>Pristine Split Check:</strong> Zero prior held-out test evaluations
                  recorded for split <code>{selectedArtifact?.split_id}</code>.
                </div>
              )}

              <label style={{ display: "flex", gap: "0.5rem", alignItems: "center", fontWeight: 600 }}>
                <input
                  type="checkbox"
                  checked={confirmed}
                  onChange={(e) => setConfirmed(e.target.checked)}
                />
                I confirm model selection, hyperparameters, and any decision threshold are locked
                and ready for final held-out test evaluation.
              </label>
            </section>
          )}

          <div className="prep-step-actions">
            <button
              type="submit"
              className="btn btn-primary"
              disabled={submitting || !selectedArtifact || (needsConfirmation && !confirmed)}
            >
              {submitting
                ? "Submitting Evaluation…"
                : needsConfirmation
                  ? "Confirm & Run Final Held-Out Evaluation"
                  : "Run Diagnostic Evaluation"}
            </button>
          </div>
        </form>
      )}
    </main>
  );
}

export default FinalEvaluationReviewPage;
