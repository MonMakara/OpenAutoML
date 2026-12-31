import { useEffect, useState } from "react";

import {
  compareModelsAcrossRuns,
  listModelEvaluations,
} from "../../services/evaluationApi.js";
import { listOptimizationRuns } from "../../services/optimizationApi.js";
import { listTrainingRuns } from "../../services/trainingApi.js";
import BarHistogramChart from "../eda/charts/BarHistogramChart.jsx";
import HistoricalComparisonPanel from "../lifecycle/HistoricalComparisonPanel.jsx";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import "../optimization/optimization.css";
import "../training/training.css";
import "./evaluation.css";

const DEFAULT_API = {
  listTrainingRuns,
  listOptimizationRuns,
  listModelEvaluations,
  compareModelsAcrossRuns,
};

function fmt(v, d = 4) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(d);
}

function ModelComparisonPage({ api = DEFAULT_API }) {
  const [trainingRuns, setTrainingRuns] = useState([]);
  const [optRuns, setOptRuns] = useState([]);
  const [evals, setEvals] = useState([]);
  const [selectedTrainIds, setSelectedTrainIds] = useState([]);
  const [selectedOptIds, setSelectedOptIds] = useState([]);
  const [selectedEvalIds, setSelectedEvalIds] = useState([]);
  const [sortMode, setSortMode] = useState("metric");
  const [comparison, setComparison] = useState(null);
  const [loading, setLoading] = useState(true);
  const [comparing, setComparing] = useState(false);
  const [error, setError] = useState("");
  const [activeMode, setActiveMode] = useState("standard");

  useEffect(() => {
    const controller = new AbortController();
    async function loadLists() {
      setLoading(true);
      setError("");
      try {
        const [tr, op, ev] = await Promise.all([
          api.listTrainingRuns({ limit: 50, offset: 0, signal: controller.signal }),
          api.listOptimizationRuns({ limit: 50, offset: 0, signal: controller.signal }),
          api.listModelEvaluations({ limit: 50, offset: 0, signal: controller.signal }),
        ]);
        if (!controller.signal.aborted) {
          setTrainingRuns(tr?.items || []);
          setOptRuns(op?.items || []);
          setEvals(ev?.items || []);
        }
      } catch (err) {
        if (err.name !== "AbortError") setError(err.message || "Failed to load runs for comparison.");
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    loadLists();
    return () => controller.abort();
  }, [api]);

  const toggle = (setter, id) => {
    setter((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const handleCompare = async (e) => {
    e.preventDefault();
    setComparing(true);
    setError("");
    try {
      const res = await api.compareModelsAcrossRuns({
        training_run_ids: selectedTrainIds,
        optimization_run_ids: selectedOptIds,
        evaluation_ids: selectedEvalIds,
        sort_mode: sortMode,
      });
      setComparison(res);
    } catch (err) {
      setError(err.message || "Comparison request failed.");
    } finally {
      setComparing(false);
    }
  };

  const totalSelected =
    selectedTrainIds.length + selectedOptIds.length + selectedEvalIds.length;

  return (
    <main>
      <header className="app-header">
        <div>
          <h1 className="app-title">Comprehensive Model Comparison</h1>
          <p className="app-subtitle">
            Compare compatible Standard Training and Automated Optimization candidates strictly
            within matching datasets, splits, tasks, and metrics.
          </p>
        </div>
        <div className="eda-header-actions">
          <a href="#/evaluations/final" className="btn btn-primary btn-sm">
            Final Test Review
          </a>
          <a href="#/evaluations" className="btn btn-secondary btn-sm">
            Evaluation History
          </a>
          <a href="#/" className="btn btn-secondary btn-sm">
            Dashboard
          </a>
        </div>
      </header>

      {error && (
        <div className="alert-error" role="alert">
          {error}
        </div>
      )}

      <div className="eda-tabs" role="tablist" aria-label="Comparison modes">
        <button
          type="button"
          role="tab"
          aria-selected={activeMode === "standard"}
          className={`eda-tab ${activeMode === "standard" ? "active" : ""}`}
          onClick={() => setActiveMode("standard")}
        >
          Standard Comparison
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeMode === "historical"}
          className={`eda-tab ${activeMode === "historical" ? "active" : ""}`}
          onClick={() => setActiveMode("historical")}
        >
          Historical & Registry Comparison
        </button>
      </div>

      {activeMode === "historical" ? (
        <HistoricalComparisonPanel
          trainingRuns={trainingRuns}
          optimizationRuns={optRuns}
        />
      ) : null}

      {activeMode === "standard" && loading ? (
        <section className="card">
          <p className="muted">Loading training runs, optimization runs, and evaluations…</p>
        </section>
      ) : (
        <div className="stack">
          <form className="card stack" onSubmit={handleCompare}>
            <h2>1. Select Runs to Compare ({totalSelected} selected)</h2>
            <div className="opt-chart-grid">
              <div className="opt-space-panel">
                <strong>Standard Training Runs ({trainingRuns.length})</strong>
                {trainingRuns.length === 0 && <p className="muted">No training runs yet.</p>}
                {trainingRuns.map((r) => (
                  <label key={r.id} className="prep-col-chip">
                    <input
                      type="checkbox"
                      checked={selectedTrainIds.includes(r.id)}
                      onChange={() => toggle(setSelectedTrainIds, r.id)}
                    />
                    {r.name} ({r.problem_type.replaceAll("_", " ")} · {r.primary_metric})
                  </label>
                ))}
              </div>
              <div className="opt-space-panel">
                <strong>Optimization Runs ({optRuns.length})</strong>
                {optRuns.length === 0 && <p className="muted">No optimization runs yet.</p>}
                {optRuns.map((r) => (
                  <label key={r.id} className="prep-col-chip">
                    <input
                      type="checkbox"
                      checked={selectedOptIds.includes(r.id)}
                      onChange={() => toggle(setSelectedOptIds, r.id)}
                    />
                    {r.name} ({r.method.replaceAll("_", " ")} · {r.primary_metric})
                  </label>
                ))}
              </div>
            </div>

            {evals.length > 0 && (
              <div className="opt-space-panel">
                <strong>Persisted Evaluations ({evals.length})</strong>
                <div className="train-tag-row">
                  {evals.map((ev) => (
                    <label key={ev.id} className="prep-col-chip">
                      <input
                        type="checkbox"
                        checked={selectedEvalIds.includes(ev.id)}
                        onChange={() => toggle(setSelectedEvalIds, ev.id)}
                      />
                      {ev.name} [{ev.evaluation_source}]
                    </label>
                  ))}
                </div>
              </div>
            )}

            <div className="eda-controls">
              <div className="eda-control-group">
                <label htmlFor="comp-sort-mode">Ranking Criterion</label>
                <select
                  id="comp-sort-mode"
                  value={sortMode}
                  onChange={(e) => setSortMode(e.target.value)}
                >
                  <option value="metric">Primary Development Metric</option>
                  <option value="variability">Lowest CV Variability (SD)</option>
                  <option value="training_time">Fastest Training Duration</option>
                  <option value="inference_time">Fastest Inference Duration</option>
                </select>
              </div>
              <button
                type="submit"
                className="btn btn-primary"
                disabled={comparing || totalSelected === 0}
              >
                {comparing ? "Comparing…" : "Compare Compatible Models"}
              </button>
            </div>
          </form>

          {comparison && (
            <div className="stack">
              {(comparison.warnings || []).map((w, idx) => (
                <div key={idx} className="eda-warning-box" role="note">
                  {w}
                </div>
              ))}

              {(comparison.comparison_groups || []).map((grp) => {
                const metricName = grp.ranking_criterion?.metric || "score";
                const ranked = grp.ranked_candidates || [];
                const positiveScores = ranked.every((r) => (r.ranking_score ?? 0) >= 0);
                return (
                  <section key={grp.group_id} className="card stack">
                    <h2>
                      Compatible Comparison Group ({grp.comparability_context?.problem_type?.replaceAll("_", " ")})
                    </h2>
                    <div className="eda-note-box">
                      <strong>Source:</strong> {grp.comparability_context?.evaluation_source} ·{" "}
                      <strong>Split:</strong> <code>{grp.comparability_context?.split_id}</code> ·{" "}
                      <strong>Ranking Criterion:</strong> {metricName} (
                      {grp.ranking_criterion?.direction}) by {grp.ranking_criterion?.sort_mode}
                    </div>

                    <div className="table-scroll">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Rank</th>
                            <th>Workflow</th>
                            <th>Algorithm</th>
                            <th>{metricName} (mean ± std)</th>
                            <th>Duration (s)</th>
                          </tr>
                        </thead>
                        <tbody>
                          {ranked.map((row) => (
                            <tr key={row.entry_id}>
                              <td>#{row.rank}</td>
                              <td>
                                <span className="format-pill">{row.source_kind}</span>
                              </td>
                              <td>
                                <strong>{row.display_name}</strong> ({row.label})
                              </td>
                              <td>
                                <strong>{fmt(row.ranking_score)}</strong>
                                {row.ranking_std != null && (
                                  <span className="muted"> ± {fmt(row.ranking_std)}</span>
                                )}
                              </td>
                              <td>{fmt(row.training_duration_seconds, 2)}</td>
                            </tr>
                          ))}
                          {(grp.baselines || []).map((b) => (
                            <tr key={b.entry_id}>
                              <td>Baseline</td>
                              <td>
                                <span className="format-pill">{b.source_kind}</span>
                              </td>
                              <td>{b.display_name}</td>
                              <td>{fmt(b.ranking_score)}</td>
                              <td>{fmt(b.training_duration_seconds, 2)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    {ranked.length > 0 && positiveScores && (
                      <div className="opt-chart-grid">
                        <BarHistogramChart
                          title={`Candidate Comparison (${metricName})`}
                          subtitle={`Compatible group — ${grp.ranking_criterion?.direction}`}
                          xLabel="Candidate"
                          yLabel={metricName}
                          items={ranked.slice(0, 12).map((r) => ({
                            label: r.label || r.display_name,
                            value: Number(r.ranking_score ?? 0),
                          }))}
                        />
                        <BarHistogramChart
                          title="Training Duration Comparison"
                          subtitle="Seconds per candidate"
                          xLabel="Candidate"
                          yLabel="Seconds"
                          items={ranked.slice(0, 12).map((r) => ({
                            label: r.label || r.display_name,
                            value: Number(r.training_duration_seconds ?? 0),
                          }))}
                        />
                      </div>
                    )}
                  </section>
                );
              })}

              {(comparison.held_out_reports || []).length > 0 && (
                <section className="card stack">
                  <h2>Separate Held-Out Final Evaluation Reports</h2>
                  <p className="muted" style={{ margin: 0 }}>
                    Held-out test results are reported separately outside the development selection
                    leaderboard to prevent test-set-driven model selection.
                  </p>
                  <div className="table-scroll">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Evaluation</th>
                          <th>Algorithm</th>
                          <th>Primary Metric</th>
                          <th>Held-Out Score</th>
                        </tr>
                      </thead>
                      <tbody>
                        {comparison.held_out_reports.map((h) => (
                          <tr key={h.entry_id}>
                            <td>
                              <a href={`#/evaluations/${encodeURIComponent(h.run_id)}`}>
                                {h.run_name}
                              </a>
                            </td>
                            <td>{h.display_name}</td>
                            <td>{h.primary_metric}</td>
                            <td>
                              <strong>{fmt(h.metrics?.[h.primary_metric])}</strong>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}
            </div>
          )}
        </div>
      )}
    </main>
  );
}

export default ModelComparisonPage;
