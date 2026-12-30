import { useEffect, useState } from "react";

import { listExperiments } from "../../services/experimentsApi.js";
import { fetchClassificationModels, submitTrainingRun } from "../../services/trainingApi.js";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import "../experiments/experiments.css";
import "../preprocessing/preprocessing.css";
import "./training.css";

const DEFAULT_API = {
  listExperiments,
  fetchClassificationModels,
  submitTrainingRun,
};

function parseHpInput(spec, rawValue) {
  if (spec.param_type === "bool") return Boolean(rawValue);
  if (rawValue === "" && (spec.nullable || (spec.choices || []).includes(null))) {
    return null;
  }
  if (spec.param_type === "int" || spec.param_type === "int_or_none") {
    const parsed = Number.parseInt(rawValue, 10);
    return Number.isNaN(parsed) ? spec.default : parsed;
  }
  if (spec.param_type === "float") {
    const parsed = Number.parseFloat(rawValue);
    return Number.isNaN(parsed) ? spec.default : parsed;
  }
  if (rawValue === "__null__") return null;
  return rawValue;
}

function ModelSelectionPage({
  initialExperimentId = null,
  api = DEFAULT_API,
  onRunCreated = null,
}) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const [experiments, setExperiments] = useState([]);
  const [catalog, setCatalog] = useState({
    models: [],
    profiles: [],
    baseline_strategies: [],
    baseline_explanation: "",
  });

  const [uiMode, setUiMode] = useState("beginner");
  const [experimentId, setExperimentId] = useState(initialExperimentId || "");
  const [runName, setRunName] = useState("Classification Training Run");
  const [profile, setProfile] = useState("balanced");
  const [includeBaseline, setIncludeBaseline] = useState(true);
  const [baselineStrategy, setBaselineStrategy] = useState("most_frequent");
  const [selectedModelIds, setSelectedModelIds] = useState([]);
  const [hyperparamsByModel, setHyperparamsByModel] = useState({});
  const [maxDuration, setMaxDuration] = useState("");
  const [maxWorkers, setMaxWorkers] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    async function loadInitial() {
      setLoading(true);
      setError("");
      try {
        const [expRes, catRes] = await Promise.all([
          api.listExperiments({ limit: 100, offset: 0, signal: controller.signal }),
          api.fetchClassificationModels({ signal: controller.signal }),
        ]);
        const clsExps = (expRes.items || []).filter(
          (e) =>
            e.problem_type === "binary_classification" ||
            e.problem_type === "multiclass_classification"
        );
        setExperiments(clsExps);
        setCatalog(catRes || { models: [], profiles: [], baseline_strategies: [] });

        if (!initialExperimentId && clsExps.length > 0) {
          setExperimentId(clsExps[0].id);
        }
        const defaults = {};
        (catRes?.models || []).forEach((m) => {
          defaults[m.id] = { ...(m.default_hyperparameters || {}) };
        });
        setHyperparamsByModel(defaults);

        const balancedProf = (catRes?.profiles || []).find((p) => p.id === "balanced");
        if (balancedProf?.model_ids?.length) {
          setSelectedModelIds(balancedProf.model_ids);
        }
      } catch (err) {
        if (err.name === "AbortError") return;
        setError(err.message || "Failed to load classification models or experiments.");
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    loadInitial();
    return () => controller.abort();
  }, [api, initialExperimentId]);

  const nonBaselineModels = (catalog.models || []).filter((m) => !m.is_baseline);
  const selectedExp = experiments.find((e) => e.id === experimentId);

  const toggleModel = (modelId) => {
    setProfile("custom");
    setSelectedModelIds((prev) =>
      prev.includes(modelId) ? prev.filter((id) => id !== modelId) : [...prev, modelId]
    );
  };

  const updateHp = (modelId, spec, rawValue) => {
    const val = parseHpInput(spec, rawValue);
    setHyperparamsByModel((prev) => ({
      ...prev,
      [modelId]: { ...(prev[modelId] || {}), [spec.name]: val },
    }));
  };

  const resetModelDefaults = (model) => {
    setHyperparamsByModel((prev) => ({
      ...prev,
      [model.id]: { ...(model.default_hyperparameters || {}) },
    }));
  };

  const handleProfileSelect = (nextProfile) => {
    setProfile(nextProfile);
    const profSpec = (catalog.profiles || []).find((p) => p.id === nextProfile);
    if (profSpec?.model_ids?.length) {
      setSelectedModelIds(profSpec.model_ids);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!experimentId) {
      setError("Please select a classification experiment first.");
      return;
    }
    setSubmitting(true);
    setError("");
    try {
      const useCustom = uiMode === "advanced" || profile === "custom";
      const candidates = useCustom
        ? selectedModelIds.map((mid) => ({
            model_id: mid,
            hyperparameters: hyperparamsByModel[mid] || {},
          }))
        : [];
      const payload = {
        name: runName.trim() || "Classification Training Run",
        profile: useCustom ? "custom" : profile,
        include_baseline: includeBaseline,
        baseline_strategy: baselineStrategy,
        candidates,
      };
      if (maxDuration) payload.max_training_duration_seconds = Number(maxDuration);
      if (maxWorkers) payload.max_cpu_workers = Number(maxWorkers);

      const created = await api.submitTrainingRun(experimentId, payload);
      if (onRunCreated) {
        onRunCreated(created);
      } else {
        window.location.hash = `#/training/${encodeURIComponent(created.id)}`;
      }
    } catch (err) {
      setError(err.message || "Failed to start classification training run.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <main>
      <header className="app-header">
        <div>
          <h1 className="app-title">Classification Model Training</h1>
          <p className="app-subtitle">
            Select a validated classification experiment and configure candidate algorithms from the
            authoritative backend registry.
          </p>
        </div>
        <div className="eda-header-actions">
          <div className="exp-mode-toggle" role="group" aria-label="Configuration mode">
            <button
              type="button"
              className={uiMode === "beginner" ? "active" : ""}
              onClick={() => setUiMode("beginner")}
            >
              Beginner Mode
            </button>
            <button
              type="button"
              className={uiMode === "advanced" ? "active" : ""}
              onClick={() => setUiMode("advanced")}
            >
              Advanced Mode
            </button>
          </div>
          <a href="#/training" className="btn btn-secondary btn-sm">
            Training History
          </a>
          <a href="#/experiments" className="btn btn-secondary btn-sm">
            Experiments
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
          <p className="muted">Loading classification experiments and algorithm registry…</p>
        </section>
      ) : (
        <form className="stack" onSubmit={handleSubmit}>
          <section className="card stack">
            <h2>1. Experiment &amp; Run Settings</h2>
            <div className="eda-controls">
              <div className="eda-control-group">
                <label htmlFor="train-exp-select">Classification Experiment</label>
                <select
                  id="train-exp-select"
                  value={experimentId}
                  onChange={(e) => setExperimentId(e.target.value)}
                >
                  <option value="">Choose a classification experiment…</option>
                  {experiments.map((exp) => (
                    <option key={exp.id} value={exp.id}>
                      {exp.name} — {exp.problem_type.replaceAll("_", " ")} ({exp.status})
                    </option>
                  ))}
                </select>
              </div>
              <div className="eda-control-group">
                <label htmlFor="train-run-name">Training Run Name</label>
                <input
                  id="train-run-name"
                  type="text"
                  maxLength={120}
                  value={runName}
                  onChange={(e) => setRunName(e.target.value)}
                />
              </div>
            </div>
            {experiments.length === 0 && (
              <div className="eda-warning-box">
                No classification experiments found yet.{" "}
                <a href="#/experiments/new">Create a classification experiment first</a>.
              </div>
            )}
            {selectedExp && (
              <div className="eda-note-box">
                <strong>Target:</strong> {selectedExp.target_column} ·{" "}
                <strong>Problem:</strong> {selectedExp.problem_type.replaceAll("_", " ")} ·{" "}
                <strong>Status:</strong> {selectedExp.status}
              </div>
            )}
          </section>

          <section className="card stack">
            <h2>2. Baseline Comparison</h2>
            <div className="eda-controls">
              <label className="prep-col-chip">
                <input
                  type="checkbox"
                  checked={includeBaseline}
                  onChange={(e) => setIncludeBaseline(e.target.checked)}
                />
                Include DummyClassifier Baseline
              </label>
              {includeBaseline && (
                <div className="eda-control-group">
                  <label htmlFor="train-baseline-strategy">Baseline Strategy</label>
                  <select
                    id="train-baseline-strategy"
                    value={baselineStrategy}
                    onChange={(e) => setBaselineStrategy(e.target.value)}
                  >
                    {(catalog.baseline_strategies || []).map((bs) => (
                      <option key={bs.id} value={bs.id}>
                        {bs.label}
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>
            {catalog.baseline_explanation && (
              <p className="muted">{catalog.baseline_explanation}</p>
            )}
          </section>

          {uiMode === "beginner" ? (
            <section className="card stack">
              <h2>3. Select Training Profile</h2>
              <div className="eda-controls">
                <div className="eda-control-group">
                  <label htmlFor="train-profile-select">Model Profile</label>
                  <select
                    id="train-profile-select"
                    value={profile}
                    onChange={(e) => handleProfileSelect(e.target.value)}
                  >
                    {(catalog.profiles || [])
                      .filter((p) => p.id !== "custom")
                      .map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.label} ({(p.model_ids || []).length} models)
                        </option>
                      ))}
                  </select>
                </div>
              </div>
              {(() => {
                const activeProf = (catalog.profiles || []).find((p) => p.id === profile);
                return activeProf ? (
                  <div className="eda-note-box">
                    <strong>{activeProf.label}:</strong> {activeProf.description}
                  </div>
                ) : null;
              })()}
            </section>
          ) : (
            <section className="card stack">
              <h2>3. Choose Candidate Algorithms &amp; Hyperparameters</h2>
              <div className="train-model-grid">
                {nonBaselineModels.map((model) => {
                  const isSelected = selectedModelIds.includes(model.id);
                  const hpValues = hyperparamsByModel[model.id] || {};
                  return (
                    <div
                      key={model.id}
                      className={`train-model-card ${isSelected ? "selected" : ""} ${
                        model.available ? "" : "unavailable"
                      }`}
                    >
                      <label style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                        <input
                          type="checkbox"
                          disabled={!model.available}
                          checked={isSelected && model.available}
                          onChange={() => toggleModel(model.id)}
                        />
                        <strong>{model.display_name}</strong>
                      </label>
                      <p className="muted" style={{ margin: 0, fontSize: "0.85rem" }}>
                        {model.description}
                      </p>
                      <div className="train-tag-row">
                        <span className="format-pill">Cost: {model.computational_cost}</span>
                        {model.scaling_recommended && (
                          <span className="format-pill">Scaling recommended</span>
                        )}
                        {model.supports_class_weight && (
                          <span className="format-pill">Class weight</span>
                        )}
                        {!model.available && <span className="format-pill">Unavailable</span>}
                      </div>
                      {!model.available && model.dependency_note && (
                        <p className="muted" style={{ margin: 0, fontSize: "0.8rem" }}>
                          {model.dependency_note}
                        </p>
                      )}
                      {isSelected && model.available && (model.hyperparameters || []).length > 0 && (
                        <div className="stack">
                          <div className="train-hp-grid">
                            {model.hyperparameters.map((hp) => {
                              const inputId = `hp-${model.id}-${hp.name}`;
                              const val = hpValues[hp.name];
                              return (
                                <div key={hp.name} className="eda-control-group">
                                  <label htmlFor={inputId}>{hp.name}</label>
                                  {hp.param_type === "choice" ? (
                                    <select
                                      id={inputId}
                                      value={val === null ? "__null__" : String(val ?? "")}
                                      onChange={(e) => updateHp(model.id, hp, e.target.value)}
                                    >
                                      {(hp.choices || []).map((c) => (
                                        <option
                                          key={String(c)}
                                          value={c === null ? "__null__" : String(c)}
                                        >
                                          {c === null ? "None" : String(c)}
                                        </option>
                                      ))}
                                    </select>
                                  ) : hp.param_type === "bool" ? (
                                    <input
                                      id={inputId}
                                      type="checkbox"
                                      checked={Boolean(val)}
                                      onChange={(e) => updateHp(model.id, hp, e.target.checked)}
                                    />
                                  ) : (
                                    <input
                                      id={inputId}
                                      type="number"
                                      step={hp.param_type === "float" ? "any" : "1"}
                                      min={hp.min_value ?? undefined}
                                      max={hp.max_value ?? undefined}
                                      placeholder={hp.nullable ? "None" : undefined}
                                      value={val === null || val === undefined ? "" : val}
                                      onChange={(e) => updateHp(model.id, hp, e.target.value)}
                                    />
                                  )}
                                </div>
                              );
                            })}
                          </div>
                          <div>
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              onClick={() => resetModelDefaults(model)}
                            >
                              Reset {model.display_name} Defaults
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>

              <div className="eda-controls" style={{ marginTop: "0.5rem" }}>
                <div className="eda-control-group">
                  <label htmlFor="train-max-duration">Override Max Duration (s, optional)</label>
                  <input
                    id="train-max-duration"
                    type="number"
                    min="10"
                    max="7200"
                    value={maxDuration}
                    onChange={(e) => setMaxDuration(e.target.value)}
                  />
                </div>
                <div className="eda-control-group">
                  <label htmlFor="train-max-workers">Override CPU Workers (1–16, optional)</label>
                  <input
                    id="train-max-workers"
                    type="number"
                    min="1"
                    max="16"
                    value={maxWorkers}
                    onChange={(e) => setMaxWorkers(e.target.value)}
                  />
                </div>
              </div>
            </section>
          )}

          <div className="prep-step-actions">
            <button
              type="submit"
              className="btn btn-primary"
              disabled={submitting || !experimentId}
            >
              {submitting ? "Submitting Training Run…" : "Start Classification Training"}
            </button>
          </div>
        </form>
      )}
    </main>
  );
}

export default ModelSelectionPage;
