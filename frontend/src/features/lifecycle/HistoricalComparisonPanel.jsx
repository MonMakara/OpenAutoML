import { useEffect, useState } from "react";

import {
  compareHistoricalEntries,
  listRegisteredModels,
} from "../../services/lifecycleApi.js";
import "./lifecycle.css";

const DEFAULT_API = {
  listRegisteredModels,
  compareHistoricalEntries,
};

function HistoricalComparisonPanel({
  trainingRuns = [],
  optimizationRuns = [],
  api = DEFAULT_API,
}) {
  const [modelVersions, setModelVersions] = useState([]);
  const [selectedTrainIds, setSelectedTrainIds] = useState([]);
  const [selectedOptIds, setSelectedOptIds] = useState([]);
  const [selectedMvIds, setSelectedMvIds] = useState([]);
  const [result, setResult] = useState(null);
  const [comparing, setComparing] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    async function loadModels() {
      try {
        const res = await api.listRegisteredModels({ limit: 50, offset: 0 }, { signal: controller.signal });
        if (controller.signal.aborted) return;
        const versions = [];
        for (const m of res?.items || []) {
          if (m.latest_version) {
            versions.push({
              id: m.latest_version.id,
              label: `${m.name} v${m.latest_version.version_number} (${m.latest_version.lifecycle_state})`,
            });
          }
          if (
            m.preferred_version &&
            m.preferred_version.id !== m.latest_version?.id
          ) {
            versions.push({
              id: m.preferred_version.id,
              label: `${m.name} v${m.preferred_version.version_number} (preferred)`,
            });
          }
        }
        setModelVersions(versions);
      } catch {
        // Non-blocking when no models are registered yet.
      }
    }
    loadModels();
    return () => controller.abort();
  }, [api]);

  const toggle = (setter, id) => {
    setter((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  async function handleCompare() {
    setComparing(true);
    setError("");
    try {
      const res = await api.compareHistoricalEntries({
        training_run_ids: selectedTrainIds,
        optimization_run_ids: selectedOptIds,
        model_version_ids: selectedMvIds,
      });
      setResult(res);
    } catch (err) {
      setError(err?.message || "Historical comparison failed.");
    } finally {
      setComparing(false);
    }
  }

  const totalSelected =
    selectedTrainIds.length + selectedOptIds.length + selectedMvIds.length;

  return (
    <section className="card" style={{ marginTop: "1.25rem" }}>
      <h2>Historical Cross-Experiment & Registered Model Comparison</h2>
      <p className="muted">
        Compare historical training runs, optimization runs, and registered model versions.
        Incompatible entries (different dataset checksums, splits, tasks, or metrics) are shown
        side-by-side in descriptive mode without numeric ranking.
      </p>

      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}

      <div className="lifecycle-split-2">
        <div>
          <h3>Training & Optimization Runs</h3>
          {trainingRuns.slice(0, 10).map((tr) => (
            <label key={tr.id} style={{ display: "block", marginBottom: "0.3rem" }}>
              <input
                type="checkbox"
                checked={selectedTrainIds.includes(tr.id)}
                onChange={() => toggle(setSelectedTrainIds, tr.id)}
              />{" "}
              [Train] {tr.name} ({tr.problem_type})
            </label>
          ))}
          {optimizationRuns.slice(0, 10).map((op) => (
            <label key={op.id} style={{ display: "block", marginBottom: "0.3rem" }}>
              <input
                type="checkbox"
                checked={selectedOptIds.includes(op.id)}
                onChange={() => toggle(setSelectedOptIds, op.id)}
              />{" "}
              [Opt] {op.name} ({op.problem_type})
            </label>
          ))}
        </div>
        <div>
          <h3>Registered Model Versions</h3>
          {modelVersions.length === 0 ? (
            <p className="muted">No registered model versions yet.</p>
          ) : (
            modelVersions.map((mv) => (
              <label key={mv.id} style={{ display: "block", marginBottom: "0.3rem" }}>
                <input
                  type="checkbox"
                  checked={selectedMvIds.includes(mv.id)}
                  onChange={() => toggle(setSelectedMvIds, mv.id)}
                />{" "}
                {mv.label}
              </label>
            ))
          )}
        </div>
      </div>

      <div style={{ marginTop: "0.75rem" }}>
        <button
          type="button"
          className="btn btn-primary btn-sm"
          disabled={totalSelected < 2 || comparing}
          onClick={handleCompare}
        >
          {comparing ? "Comparing..." : `Compare Historical Entries (${totalSelected})`}
        </button>
      </div>

      {result && (
        <div style={{ marginTop: "1rem" }}>
          <div className="lifecycle-notice" role="status">
            <strong>
              Mode:{" "}
              {result.strictly_comparable
                ? "Strictly Comparable (Ranked)"
                : "Descriptive Only (Incompatible — Ranking Disabled)"}
            </strong>
            {(result.incompatibility_reasons || []).length > 0 && (
              <ul>
                {result.incompatibility_reasons.map((reason, idx) => (
                  <li key={idx}>{reason}</li>
                ))}
              </ul>
            )}
          </div>

          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  {result.strictly_comparable && <th scope="col">Rank</th>}
                  <th scope="col">Entry</th>
                  <th scope="col">Type</th>
                  <th scope="col">Task</th>
                  <th scope="col">Metric</th>
                  <th scope="col">Score</th>
                  <th scope="col">Dataset Checksum</th>
                </tr>
              </thead>
              <tbody>
                {(result.entries || []).map((entry, idx) => (
                  <tr key={`${entry.entry_type}-${entry.entry_id}-${idx}`}>
                    {result.strictly_comparable && <td>{entry.rank ?? "—"}</td>}
                    <td>{entry.label || entry.entry_id}</td>
                    <td>{entry.entry_type}</td>
                    <td>{entry.problem_type}</td>
                    <td>{entry.primary_metric || "—"}</td>
                    <td>
                      {entry.primary_metric_value !== null &&
                      entry.primary_metric_value !== undefined
                        ? Number(entry.primary_metric_value).toFixed(4)
                        : "—"}
                    </td>
                    <td>
                      <code>{entry.dataset_checksum?.slice(0, 10) || "—"}</code>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}

export default HistoricalComparisonPanel;
