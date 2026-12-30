import { useEffect, useState } from "react";

import { listExperiments } from "../../services/experimentsApi.js";
import {
  fetchClassificationModels,
  fetchRegressionModels,
  submitTrainingRun,
} from "../../services/trainingApi.js";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import "../experiments/experiments.css";
import "../preprocessing/preprocessing.css";
import "./training.css";

const DEFAULT_API = {
  listExperiments,
  fetchClassificationModels,
  fetchRegressionModels,
  submitTrainingRun,
};

const SUPPORTED_PROBLEM_TYPES = new Set([
  "binary_classification",
  "multiclass_classification",
  "regression",
]);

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
  const [catalogLoading, setCatalogLoading] = useState(false);
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const [experiments, setExperiments] = useState([]);
  const [catalogsByFamily, setCatalogsByFamily] = useState({});

  const [uiMode, setUiMode] = useState("beginner");
  const [experimentId, setExperimentId] = useState(initialExperimentId || "");
  const [runName, setRunName] = useState("Supervised Training Run");
  const [profile, setProfile] = useState("balanced");
  const [includeBaseline, setIncludeBaseline] = useState(true);
  const [baselineStrategy, setBaselineStrategy] = useState("most_frequent");
  const [baselineQuantile, setBaselineQuantile] = useState("0.5");
  const [baselineConstant, setBaselineConstant] = useState("0");
  const [targetTransform, setTargetTransform] = useState("none");
  const [selectedModelIds, setSelectedModelIds] = useState([]);
  const [hyperparamsByModel, setHyperparamsByModel] = useState({});
  const [maxDuration, setMaxDuration] = useState("");
  const [maxWorkers, setMaxWorkers] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    async function loadExperimentsList() {
      setLoading(true);
      setError("");
      try {
        const expRes = await api.listExperiments({
          limit: 100,
          offset: 0,
          signal: controller.signal,
        });
        const supportedExps = (expRes.items || []).filter((e) =>
          SUPPORTED_PROBLEM_TYPES.has(e.problem_type)
        );
        setExperiments(supportedExps);

        let chosen = supportedExps.find((e) => e.id === initialExperimentId) || null;
        if (!chosen && !initialExperimentId && supportedExps.length > 0) {
          chosen = supportedExps[0];
          setExperimentId(chosen.id);
        }
      } catch (err) {
        if (err.name === "AbortError") return;
        setError(err.message || "Failed to load experiments.");
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    loadExperimentsList();
    return () => controller.abort();
  }, [api, initialExperimentId]);

  const selectedExp = experiments.find((e) => e.id === experimentId) || null;
  const taskFamily = selectedExp?.problem_type === "regression" ? "regression" : "classification";
  const isRegression = taskFamily === "regression";
  const catalog = catalogsByFamily[taskFamily] || {
    models: [],
    profiles: [],
    baseline_strategies: [],
    baseline_explanation: "",
    target_transforms: [],
  };

  useEffect(() => {
    if (loading) return;
    const cached = catalogsByFamily[taskFamily];
    if (cached) {
      const balancedProf = (cached.profiles || []).find((p) => p.id === "balanced");
      setSelectedModelIds(balancedProf?.model_ids || []);
      setBaselineStrategy(taskFamily === "regression" ? "mean" : "most_frequent");
      if (taskFamily !== "regression") {
        setTargetTransform("none");
      }
      return;
    }

    const controller = new AbortController();
    async function loadCatalog() {
      setCatalogLoading(true);
      setError("");
      try {
        const fetcher =
          taskFamily === "regression"
            ? api.fetchRegressionModels || fetchRegressionModels
            : api.fetchClassificationModels || fetchClassificationModels;
        const catRes = await fetcher({ signal: controller.signal });
        const normalized = catRes || {
          models: [],
          profiles: [],
          baseline_strategies: [],
          baseline_explanation: "",
          target_transforms: [],
        };
        setCatalogsByFamily((prev) => ({ ...prev, [taskFamily]: normalized }));

        setHyperparamsByModel((prev) => {
          const next = { ...prev };
          (normalized.models || []).forEach((m) => {
            if (!next[m.id]) {
              next[m.id] = { ...(m.default_hyperparameters || {}) };
            }
          });
          return next;
        });

        const balancedProf = (normalized.profiles || []).find((p) => p.id === "balanced");
        setSelectedModelIds(balancedProf?.model_ids || []);
        setBaselineStrategy(taskFamily === "regression" ? "mean" : "most_frequent");
        if (taskFamily !== "regression") {
          setTargetTransform("none");
        }
      } catch (err) {
        if (err.name === "AbortError") return;
        setError(err.message || `Failed to load ${taskFamily} algorithm registry.`);
      } finally {
        if (!controller.signal.aborted) setCatalogLoading(false);
      }
    }
    loadCatalog();
    return () => controller.abort();
  }, [api, catalogsByFamily, loading, taskFamily]);

  const nonBaselineModels = (catalog.models || []).filter((m) => !m.is_baseline);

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
      setError("Please select an experiment first.");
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
        name:
          runName.trim() ||
          (isRegression ? "Regression Training Run" : "Classification Training Run"),
        profile: useCustom ? "custom" : profile,
        include_baseline: includeBaseline,
        baseline_strategy: baselineStrategy,
        candidates,
      };
      if (isRegression) {
        if (includeBaseline && baselineStrategy === "quantile") {
          payload.baseline_quantile = Number.parseFloat(baselineQuantile);
        }
        if (includeBaseline && baselineStrategy === "constant") {
          payload.baseline_constant = Number.parseFloat(baselineConstant);
        }
        if (targetTransform && targetTransform !== "none") {
          payload.target_transform = { method: targetTransform };
        }
      }
      if (maxDuration) payload.max_training_duration_seconds = Number(maxDuration);
      if (maxWorkers) payload.max_cpu_workers = Number(maxWorkers);

      const created = await api.submitTrainingRun(experimentId, payload);
      if (onRunCreated) {
        onRunCreated(created);
      } else {
        window.location.hash = `#/training/${encodeURIComponent(created.id)}`;
      }
    } catch (err) {
      setError(err.message || `Failed to start ${taskFamily} training run.`);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <main>
      <header className="app-header">
        <div>
          <h1 className="app-title">
            {isRegression ? "Regression Model Training" : "Classification Model Training"}
          </h1>
          <p className="app-subtitle">
            Select a validated classification or regression experiment and configure candidate
            algorithms from the authoritative backend registry.
          </p>
        </div>
        <div className="eda-header-actions">
          <div className="exp-mode-toggle" role="navigation" aria-label="Training workflow mode">
            <button type="button" className="active" aria-current="page">
              Standard Training
            </button>
            <button
              type="button"
              onClick={() => {
                window.location.hash = experimentId
                  ? `#/optimization/new?experimentId=${encodeURIComponent(experimentId)}`
                  : "#/optimization/new";
              }}
            >
              Automated Optimization
            </button>
          </div>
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

      {loading || catalogLoading || (!catalogsByFamily[taskFamily] && !error) ? (
        <section className="card">
          <p className="muted">Loading experiments and {taskFamily} algorithm registry…</p>
        </section>
      ) : (
        <form className="stack" onSubmit={handleSubmit}>
          <section className="card stack">
            <h2>1. Experiment &amp; Run Settings</h2>
            <div className="eda-controls">
              <div className="eda-control-group">
                <label htmlFor="train-exp-select">Supervised Experiment</label>
                <select
                  id="train-exp-select"
                  value={experimentId}
                  onChange={(e) => setExperimentId(e.target.value)}
                >
                  <option value="">Choose an experiment…</option>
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
                No experiments found yet.{" "}
                <a href="#/experiments/new">Create an experiment first</a>.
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
            <h2>2. Baseline Comparison{isRegression ? " & Target Transform" : ""}</h2>
            <div className="eda-controls">
              <label className="prep-col-chip">
                <input
                  type="checkbox"
                  checked={includeBaseline}
                  onChange={(e) => setIncludeBaseline(e.target.checked)}
                />
                Include {isRegression ? "DummyRegressor" : "DummyClassifier"} Baseline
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
              {isRegression && includeBaseline && baselineStrategy === "quantile" && (
                <div className="eda-control-group">
                  <label htmlFor="train-baseline-quantile">Quantile (0.0 – 1.0)</label>
                  <input
                    id="train-baseline-quantile"
                    type="number"
                    step="0.05"
                    min="0"
                    max="1"
                    value={baselineQuantile}
                    onChange={(e) => setBaselineQuantile(e.target.value)}
                  />
                </div>
              )}
              {isRegression && includeBaseline && baselineStrategy === "constant" && (
                <div className="eda-control-group">
                  <label htmlFor="train-baseline-constant">Constant Value</label>
                  <input
                    id="train-baseline-constant"
                    type="number"
                    step="any"
                    value={baselineConstant}
                    onChange={(e) => setBaselineConstant(e.target.value)}
                  />
                </div>
              )}
              {isRegression && (catalog.target_transforms || []).length > 0 && (
                <div className="eda-control-group">
                  <label htmlFor="train-target-transform">Target Transformation (Optional)</label>
                  <select
                    id="train-target-transform"
                    value={targetTransform}
                    onChange={(e) => setTargetTransform(e.target.value)}
                  >
                    {catalog.target_transforms.map((tt) => (
                      <option key={tt.id} value={tt.id}>
                        {tt.label}
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>
            {catalog.baseline_explanation && (
              <p className="muted">{catalog.baseline_explanation}</p>
            )}
            {isRegression && targetTransform !== "none" && (
              <div className="eda-note-box">
                <strong>Target transform active ({targetTransform}):</strong> Fitted strictly on
                each training fold; validation predictions and metrics are automatically inverted
                back to original target units.
              </div>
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
                        {model.supports_sample_weight && (
                          <span className="format-pill">Sample weight</span>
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
              {submitting
                ? "Submitting Training Run…"
                : isRegression
                  ? "Start Regression Training"
                  : "Start Classification Training"}
            </button>
          </div>
        </form>
      )}
    </main>
  );
}

export default ModelSelectionPage;
