import { useEffect, useState } from "react";

import { listExperiments } from "../../services/experimentsApi.js";
import {
  fetchModelSearchSpace,
  fetchOptimizationMethods,
  submitOptimizationRun,
  validateOptimizationImport,
} from "../../services/optimizationApi.js";
import {
  fetchClassificationModels,
  fetchRegressionModels,
} from "../../services/trainingApi.js";
import SearchSpaceEditor from "./SearchSpaceEditor.jsx";
import { REUSE_OPT_CONFIG_STORAGE_KEY } from "./optimizationUtils.js";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import "../experiments/experiments.css";
import "../preprocessing/preprocessing.css";
import "../training/training.css";
import "./optimization.css";

const DEFAULT_API = {
  listExperiments,
  fetchOptimizationMethods,
  fetchModelSearchSpace,
  fetchClassificationModels,
  fetchRegressionModels,
  submitOptimizationRun,
  validateOptimizationImport,
};

const SUPPORTED_PROBLEM_TYPES = new Set([
  "binary_classification",
  "multiclass_classification",
  "regression",
]);

function OptimizationSetupPage({
  initialExperimentId = null,
  api = DEFAULT_API,
  onRunCreated = null,
  renderSearchSpaceSection = null,
}) {
  const [loading, setLoading] = useState(true);
  const [catalogLoading, setCatalogLoading] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const [experiments, setExperiments] = useState([]);
  const [methodsCatalog, setMethodsCatalog] = useState({
    methods: [],
    optuna_status: { available: false, reason: "" },
    profiles: { classification: [], regression: [] },
    hard_limits: {},
    selection_bias_note: "",
    nested_cv_note: "",
  });
  const [modelCatalogs, setModelCatalogs] = useState({});

  const [experimentId, setExperimentId] = useState(initialExperimentId || "");
  const [runName, setRunName] = useState("Hyperparameter Optimization Run");
  const [method, setMethod] = useState("random_search");
  const [profile, setProfile] = useState("balanced");
  const [selectedModelIds, setSelectedModelIds] = useState([]);
  const [searchSpacesByModel, setSearchSpacesByModel] = useState({});

  const [maxTrials, setMaxTrials] = useState(20);
  const [maxTrialsPerModel, setMaxTrialsPerModel] = useState(12);
  const [maxGridCombinations, setMaxGridCombinations] = useState(120);
  const [maxDurationSeconds, setMaxDurationSeconds] = useState(300);
  const [maxCpuWorkers, setMaxCpuWorkers] = useState(1);
  const [randomState, setRandomState] = useState(42);

  const [includeDefaultRef, setIncludeDefaultRef] = useState(true);
  const [includeBaseline, setIncludeBaseline] = useState(true);
  const [baselineStrategy, setBaselineStrategy] = useState("most_frequent");
  const [targetTransform, setTargetTransform] = useState("none");

  const [earlyStoppingEnabled, setEarlyStoppingEnabled] = useState(false);
  const [earlyStoppingValFrac, setEarlyStoppingValFrac] = useState(0.15);
  const [earlyStoppingPatience, setEarlyStoppingPatience] = useState(10);

  const [pruningEnabled, setPruningEnabled] = useState(false);
  const [pruningStrategy, setPruningStrategy] = useState("median");
  const [pruningMinTrials, setPruningMinTrials] = useState(5);
  const [pruningMinSteps, setPruningMinSteps] = useState(2);

  const [autoRefitBest, setAutoRefitBest] = useState(false);
  const [includeValInRefit, setIncludeValInRefit] = useState(false);

  const [showImportBox, setShowImportBox] = useState(false);
  const [importJsonText, setImportJsonText] = useState("");
  const [importing, setImporting] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    async function loadInitial() {
      setLoading(true);
      setError("");
      try {
        const [expRes, methRes] = await Promise.all([
          api.listExperiments({ limit: 100, offset: 0, signal: controller.signal }),
          api.fetchOptimizationMethods({ signal: controller.signal }),
        ]);
        const supported = (expRes?.items || []).filter((e) =>
          SUPPORTED_PROBLEM_TYPES.has(e.problem_type)
        );
        setExperiments(supported);
        if (methRes) {
          setMethodsCatalog(methRes);
        }

        let chosen = supported.find((e) => e.id === initialExperimentId) || null;
        if (!chosen && !initialExperimentId && supported.length > 0) {
          chosen = supported[0];
          setExperimentId(chosen.id);
        }
      } catch (err) {
        if (err.name === "AbortError") return;
        setError(err.message || "Failed to load experiments and optimization methods.");
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    loadInitial();
    return () => controller.abort();
  }, [api, initialExperimentId]);

  const selectedExp = experiments.find((e) => e.id === experimentId) || null;
  const taskFamily = selectedExp?.problem_type === "regression" ? "regression" : "classification";
  const isRegression = taskFamily === "regression";
  const modelCatalog = modelCatalogs[taskFamily] || {
    models: [],
    baseline_strategies: [],
    target_transforms: [],
  };
  const taskProfiles = methodsCatalog.profiles?.[taskFamily] || [];

  const applyImportedConfig = (cfg) => {
    if (!cfg || typeof cfg !== "object") return;
    if (cfg.name) setRunName(String(cfg.name));
    if (cfg.method) setMethod(String(cfg.method));
    if (cfg.profile) setProfile(String(cfg.profile));
    if (Array.isArray(cfg.model_ids)) setSelectedModelIds(cfg.model_ids);
    if (cfg.search_spaces && typeof cfg.search_spaces === "object") {
      setSearchSpacesByModel(cfg.search_spaces);
    }
    if (typeof cfg.max_trials === "number") setMaxTrials(cfg.max_trials);
    if (typeof cfg.max_trials_per_model === "number") {
      setMaxTrialsPerModel(cfg.max_trials_per_model);
    }
    if (typeof cfg.max_grid_combinations === "number") {
      setMaxGridCombinations(cfg.max_grid_combinations);
    }
    if (typeof cfg.max_duration_seconds === "number") {
      setMaxDurationSeconds(cfg.max_duration_seconds);
    }
    if (typeof cfg.max_cpu_workers === "number") setMaxCpuWorkers(cfg.max_cpu_workers);
    if (typeof cfg.random_state === "number") setRandomState(cfg.random_state);
    if (typeof cfg.include_default_reference === "boolean") {
      setIncludeDefaultRef(cfg.include_default_reference);
    }
    if (typeof cfg.include_baseline === "boolean") setIncludeBaseline(cfg.include_baseline);
    if (cfg.baseline_strategy) setBaselineStrategy(cfg.baseline_strategy);
    if (cfg.target_transform?.method) setTargetTransform(cfg.target_transform.method);
    if (cfg.early_stopping) {
      setEarlyStoppingEnabled(Boolean(cfg.early_stopping.enabled));
      if (typeof cfg.early_stopping.validation_fraction === "number") {
        setEarlyStoppingValFrac(cfg.early_stopping.validation_fraction);
      }
      if (typeof cfg.early_stopping.n_iter_no_change === "number") {
        setEarlyStoppingPatience(cfg.early_stopping.n_iter_no_change);
      }
    }
    if (cfg.pruning) {
      setPruningEnabled(Boolean(cfg.pruning.enabled));
      if (cfg.pruning.strategy) setPruningStrategy(cfg.pruning.strategy);
      if (typeof cfg.pruning.min_completed_trials === "number") {
        setPruningMinTrials(cfg.pruning.min_completed_trials);
      }
      if (typeof cfg.pruning.min_steps === "number") {
        setPruningMinSteps(cfg.pruning.min_steps);
      }
    }
    if (cfg.refit) {
      setAutoRefitBest(Boolean(cfg.refit.auto_refit_best));
      setIncludeValInRefit(Boolean(cfg.refit.include_validation_in_refit));
    }
  };

  useEffect(() => {
    if (loading) return;
    try {
      const saved = window.sessionStorage?.getItem(REUSE_OPT_CONFIG_STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (parsed?.experiment_id) {
          setExperimentId(parsed.experiment_id);
        }
        if (parsed?.config) {
          applyImportedConfig(parsed.config);
          setNotice("Loaded saved optimization configuration for reuse.");
        }
        window.sessionStorage.removeItem(REUSE_OPT_CONFIG_STORAGE_KEY);
      }
    } catch {
      // Ignore unavailable or malformed sessionStorage.
    }
  }, [loading]);

  useEffect(() => {
    if (loading) return;
    const applyProfileDefaults = () => {
      const balanced = (methodsCatalog.profiles?.[taskFamily] || []).find(
        (p) => p.id === "balanced"
      );
      if (balanced) {
        setProfile("balanced");
        setSelectedModelIds(balanced.default_model_ids || []);
        setMaxTrials(balanced.max_trials ?? 20);
        setMaxTrialsPerModel(balanced.max_trials_per_model ?? 12);
        setMaxGridCombinations(balanced.max_grid_combinations ?? 120);
        setMaxDurationSeconds(balanced.max_duration_seconds ?? 300);
      }
      setBaselineStrategy(taskFamily === "regression" ? "mean" : "most_frequent");
      if (taskFamily !== "regression") {
        setTargetTransform("none");
      }
      setSearchSpacesByModel({});
    };

    if (modelCatalogs[taskFamily]) {
      if (selectedModelIds.length === 0) {
        applyProfileDefaults();
      }
      return;
    }

    const controller = new AbortController();
    async function loadTaskCatalog() {
      setCatalogLoading(true);
      setError("");
      try {
        const fetcher =
          taskFamily === "regression"
            ? api.fetchRegressionModels || fetchRegressionModels
            : api.fetchClassificationModels || fetchClassificationModels;
        const catRes = await fetcher({ signal: controller.signal });
        setModelCatalogs((prev) => ({
          ...prev,
          [taskFamily]: catRes || { models: [], baseline_strategies: [], target_transforms: [] },
        }));
        applyProfileDefaults();
      } catch (err) {
        if (err.name === "AbortError") return;
        setError(err.message || `Failed to load ${taskFamily} algorithms.`);
      } finally {
        if (!controller.signal.aborted) setCatalogLoading(false);
      }
    }
    loadTaskCatalog();
    return () => controller.abort();
  }, [api, loading, methodsCatalog.profiles, modelCatalogs, selectedModelIds.length, taskFamily]);

  const nonBaselineModels = (modelCatalog.models || []).filter((m) => !m.is_baseline);

  const handleProfileChange = (nextProfile) => {
    setProfile(nextProfile);
    const spec = taskProfiles.find((p) => p.id === nextProfile);
    if (spec && nextProfile !== "custom") {
      if (spec.default_model_ids?.length) setSelectedModelIds(spec.default_model_ids);
      if (spec.max_trials) setMaxTrials(spec.max_trials);
      if (spec.max_trials_per_model) setMaxTrialsPerModel(spec.max_trials_per_model);
      if (spec.max_grid_combinations) setMaxGridCombinations(spec.max_grid_combinations);
      if (spec.max_duration_seconds) setMaxDurationSeconds(spec.max_duration_seconds);
      if (spec.default_method) {
        const optunaOk = Boolean(methodsCatalog.optuna_status?.available);
        if (spec.default_method === "optuna_tpe" && !optunaOk) {
          setMethod("random_search");
        } else {
          setMethod(spec.default_method);
        }
      }
    }
  };

  const toggleModel = (modelId) => {
    setProfile("custom");
    setSelectedModelIds((prev) => {
      const next = prev.includes(modelId)
        ? prev.filter((id) => id !== modelId)
        : [...prev, modelId];
      return next;
    });
  };

  const handleValidateImport = async () => {
    if (!selectedExp) {
      setError("Select an experiment before importing an optimization configuration.");
      return;
    }
    setImporting(true);
    setError("");
    setNotice("");
    try {
      const parsed = JSON.parse(importJsonText);
      const rawCfg = parsed.portable_config?.config || parsed.config || parsed.run_config || parsed;
      const result = await api.validateOptimizationImport(selectedExp.problem_type, rawCfg);
      applyImportedConfig(result.config || result.normalized_config || rawCfg);
      setShowImportBox(false);
      setNotice("Imported configuration validated and applied safely.");
    } catch (err) {
      setError(err.message || "Invalid optimization configuration JSON.");
    } finally {
      setImporting(false);
    }
  };

  const buildPayloadConfig = () => {
    const filteredSpaces = {};
    selectedModelIds.forEach((mid) => {
      if (searchSpacesByModel[mid] && Object.keys(searchSpacesByModel[mid]).length > 0) {
        filteredSpaces[mid] = searchSpacesByModel[mid];
      }
    });
    const cfg = {
      name: runName.trim() || "Hyperparameter Optimization Run",
      profile,
      method,
      model_ids: selectedModelIds,
      search_spaces: filteredSpaces,
      include_default_reference: includeDefaultRef,
      include_baseline: includeBaseline,
      baseline_strategy: includeBaseline ? baselineStrategy : null,
      max_trials: Number(maxTrials),
      max_trials_per_model: Number(maxTrialsPerModel),
      max_grid_combinations: Number(maxGridCombinations),
      max_duration_seconds: Number(maxDurationSeconds),
      max_cpu_workers: Number(maxCpuWorkers),
      random_state: Number(randomState),
      early_stopping: {
        enabled: earlyStoppingEnabled,
        validation_fraction: Number(earlyStoppingValFrac),
        n_iter_no_change: Number(earlyStoppingPatience),
      },
      pruning: {
        enabled: pruningEnabled,
        strategy: pruningStrategy,
        min_completed_trials: Number(pruningMinTrials),
        min_steps: Number(pruningMinSteps),
      },
      refit: {
        auto_refit_best: autoRefitBest,
        include_validation_in_refit: includeValInRefit,
      },
    };
    if (isRegression && targetTransform !== "none") {
      cfg.target_transform = { method: targetTransform };
    }
    return cfg;
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!experimentId) {
      setError("Please select a validated experiment first.");
      return;
    }
    if (selectedModelIds.length === 0) {
      setError("Select at least one compatible algorithm to optimize.");
      return;
    }
    setSubmitting(true);
    setError("");
    try {
      const created = await api.submitOptimizationRun(experimentId, buildPayloadConfig());
      if (onRunCreated) {
        onRunCreated(created);
      } else {
        window.location.hash = `#/optimization/${encodeURIComponent(created.id)}`;
      }
    } catch (err) {
      setError(err.message || "Failed to start hyperparameter optimization run.");
    } finally {
      setSubmitting(false);
    }
  };

  const refTrialsEstimate =
    (includeBaseline ? 1 : 0) + (includeDefaultRef ? selectedModelIds.length : 0);
  const tunedCap =
    method === "grid_search"
      ? Math.min(Number(maxTrials) || 0, Number(maxGridCombinations) || 0)
      : Math.min(
          Number(maxTrials) || 0,
          selectedModelIds.length * (Number(maxTrialsPerModel) || 0)
        );
  const upperBoundTrials = Math.min(
    Number(maxTrials) || 0,
    Math.max(tunedCap, 0) + refTrialsEstimate
  );

  return (
    <main>
      <header className="app-header">
        <div>
          <h1 className="app-title">Automated Hyperparameter Optimization</h1>
          <p className="app-subtitle">
            Systematically search validated hyperparameter configurations using leakage-safe
            cross-validation without touching the held-out test set.
          </p>
        </div>
        <div className="eda-header-actions">
          <div className="opt-mode-tabs" role="navigation" aria-label="Training workflow mode">
            <a
              href={
                experimentId
                  ? `#/training/new?experimentId=${encodeURIComponent(experimentId)}`
                  : "#/training/new"
              }
            >
              Standard Training
            </a>
            <span className="active" aria-current="page">
              Automated Optimization
            </span>
          </div>
          <a href="#/optimization" className="btn btn-secondary btn-sm">
            Optimization History
          </a>
          <a href="#/experiments" className="btn btn-secondary btn-sm">
            Experiments
          </a>
        </div>
      </header>

      <section className="card" style={{ marginBottom: "1rem" }}>
        <p className="muted" style={{ margin: 0, fontSize: "0.9rem" }}>
          <strong>Parameters vs. Hyperparameters:</strong> Model <em>parameters</em> (such as
          regression weights or tree splits) are learned automatically from training data.{" "}
          <em>Hyperparameters</em> (such as regularization strength, tree depth, or learning rate)
          are configuration choices evaluated here across cross-validation folds to compare
          candidates objectively.
        </p>
      </section>

      {error && (
        <div className="alert-error" role="alert">
          {error}
        </div>
      )}
      {notice && (
        <div className="eda-note-box" role="status" style={{ marginBottom: "1rem" }}>
          {notice}
        </div>
      )}

      {loading || catalogLoading ? (
        <section className="card">
          <p className="muted">Loading experiments, search methods, and algorithm registry…</p>
        </section>
      ) : (
        <form className="stack" onSubmit={handleSubmit}>
          <section className="card stack">
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                flexWrap: "wrap",
                gap: "0.5rem",
              }}
            >
              <h2 style={{ margin: 0 }}>1. Experiment &amp; Run Identity</h2>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setShowImportBox((prev) => !prev)}
              >
                {showImportBox ? "Hide JSON Import" : "Import JSON Config"}
              </button>
            </div>

            {showImportBox && (
              <div className="opt-space-panel">
                <label htmlFor="opt-import-json">
                  Paste exported optimization configuration JSON (validated strictly on backend —
                  no code execution):
                </label>
                <textarea
                  id="opt-import-json"
                  className="opt-import-textarea"
                  placeholder='{"method": "random_search", "model_ids": ["ridge"], "max_trials": 10}'
                  value={importJsonText}
                  onChange={(e) => setImportJsonText(e.target.value)}
                />
                <div>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={importing || !importJsonText.trim()}
                    onClick={handleValidateImport}
                  >
                    {importing ? "Validating…" : "Validate & Apply Config"}
                  </button>
                </div>
              </div>
            )}

            <div className="eda-controls">
              <div className="eda-control-group">
                <label htmlFor="opt-exp-select">Supervised Experiment</label>
                <select
                  id="opt-exp-select"
                  value={experimentId}
                  onChange={(e) => {
                    setExperimentId(e.target.value);
                    setSelectedModelIds([]);
                    setSearchSpacesByModel({});
                  }}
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
                <label htmlFor="opt-run-name">Optimization Run Name</label>
                <input
                  id="opt-run-name"
                  type="text"
                  maxLength={120}
                  value={runName}
                  onChange={(e) => setRunName(e.target.value)}
                />
              </div>
            </div>
            {experiments.length === 0 && (
              <div className="eda-warning-box">
                No validated experiments found.{" "}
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
            <h2>2. Optimization Method &amp; Profile</h2>
            <div className="opt-method-grid" role="radiogroup" aria-label="Optimization method">
              {(methodsCatalog.methods || []).map((m) => {
                const selected = method === m.id;
                return (
                  <label
                    key={m.id}
                    className={`opt-method-card ${selected ? "selected" : ""} ${
                      m.available ? "" : "unavailable"
                    }`}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                      <input
                        type="radio"
                        name="opt-method"
                        value={m.id}
                        disabled={!m.available}
                        checked={selected}
                        onChange={() => {
                          setMethod(m.id);
                          setProfile("custom");
                        }}
                      />
                      <strong>{m.display_name}</strong>
                      {!m.available && <span className="format-pill">Optional / Unavailable</span>}
                    </div>
                    <p className="muted" style={{ margin: 0, fontSize: "0.84rem" }}>
                      {m.description}
                    </p>
                    {!m.available && m.dependency_note && (
                      <p className="muted" style={{ margin: 0, fontSize: "0.78rem" }}>
                        {m.dependency_note}
                      </p>
                    )}
                  </label>
                );
              })}
            </div>

            <div className="eda-controls">
              <div className="eda-control-group">
                <label htmlFor="opt-profile-select">Optimization Profile</label>
                <select
                  id="opt-profile-select"
                  value={profile}
                  onChange={(e) => handleProfileChange(e.target.value)}
                >
                  {taskProfiles.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                  <option value="custom">Custom Configuration</option>
                </select>
              </div>
              {isRegression && (modelCatalog.target_transforms || []).length > 0 && (
                <div className="eda-control-group">
                  <label htmlFor="opt-target-transform">Target Transformation (Optional)</label>
                  <select
                    id="opt-target-transform"
                    value={targetTransform}
                    onChange={(e) => setTargetTransform(e.target.value)}
                  >
                    {modelCatalog.target_transforms.map((tt) => (
                      <option key={tt.id} value={tt.id}>
                        {tt.label}
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>
            {(() => {
              const activeProfile = taskProfiles.find((p) => p.id === profile);
              return activeProfile ? (
                <div className="eda-note-box">
                  <strong>{activeProfile.label}:</strong> {activeProfile.description}{" "}
                  <em>(Preserves your experiment&apos;s exact CV split — never alters folds.)</em>
                </div>
              ) : null;
            })()}
          </section>

          <section className="card stack">
            <h2>3. Candidate Algorithms ({selectedModelIds.length} selected)</h2>
            <div className="train-model-grid">
              {nonBaselineModels.map((model) => {
                const checked = selectedModelIds.includes(model.id);
                return (
                  <div
                    key={model.id}
                    className={`train-model-card ${checked ? "selected" : ""} ${
                      model.available ? "" : "unavailable"
                    }`}
                  >
                    <label style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                      <input
                        type="checkbox"
                        disabled={!model.available}
                        checked={checked && model.available}
                        onChange={() => toggleModel(model.id)}
                      />
                      <strong>{model.display_name}</strong>
                    </label>
                    <p className="muted" style={{ margin: 0, fontSize: "0.84rem" }}>
                      {model.description}
                    </p>
                    <div className="train-tag-row">
                      <span className="format-pill">Cost: {model.computational_cost}</span>
                      {model.scaling_recommended && (
                        <span className="format-pill">Scaling recommended</span>
                      )}
                      {!model.available && <span className="format-pill">Unavailable</span>}
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          {selectedModelIds.length > 0 && (
            <section className="card stack">
              <h2>4. Hyperparameter Search Spaces</h2>
              {renderSearchSpaceSection ? (
                renderSearchSpaceSection({
                  selectedModelIds,
                  method,
                  maxTrials,
                  maxTrialsPerModel,
                  maxGridCombinations,
                  searchSpacesByModel,
                  onChangeSearchSpaces: (next) => {
                    setProfile("custom");
                    setSearchSpacesByModel(next);
                  },
                })
              ) : api.fetchModelSearchSpace ? (
                <SearchSpaceEditor
                  selectedModelIds={selectedModelIds}
                  method={method}
                  maxTrials={maxTrials}
                  maxTrialsPerModel={maxTrialsPerModel}
                  maxGridCombinations={maxGridCombinations}
                  searchSpacesByModel={searchSpacesByModel}
                  onChangeSearchSpaces={(next) => {
                    setProfile("custom");
                    setSearchSpacesByModel(next);
                  }}
                  api={{ fetchModelSearchSpace: api.fetchModelSearchSpace }}
                />
              ) : (
                <p className="muted">Default validated search spaces will be applied.</p>
              )}
            </section>
          )}

          <section className="card stack">
            <h2>{selectedModelIds.length > 0 ? "5" : "4"}. Budget, Baselines &amp; Safeguards</h2>
            <div className="opt-budget-grid">
              <div className="eda-control-group">
                <label htmlFor="opt-max-trials">Max Total Trials</label>
                <input
                  id="opt-max-trials"
                  type="number"
                  min={1}
                  max={methodsCatalog.hard_limits?.max_trials || 500}
                  value={maxTrials}
                  onChange={(e) => {
                    setProfile("custom");
                    setMaxTrials(Number(e.target.value));
                  }}
                />
              </div>
              <div className="eda-control-group">
                <label htmlFor="opt-max-trials-model">Max Trials per Model</label>
                <input
                  id="opt-max-trials-model"
                  type="number"
                  min={1}
                  max={methodsCatalog.hard_limits?.max_trials_per_model || 200}
                  value={maxTrialsPerModel}
                  onChange={(e) => {
                    setProfile("custom");
                    setMaxTrialsPerModel(Number(e.target.value));
                  }}
                />
              </div>
              {method === "grid_search" && (
                <div className="eda-control-group">
                  <label htmlFor="opt-max-grid">Max Grid Combinations</label>
                  <input
                    id="opt-max-grid"
                    type="number"
                    min={1}
                    max={methodsCatalog.hard_limits?.max_grid_combinations || 500}
                    value={maxGridCombinations}
                    onChange={(e) => {
                      setProfile("custom");
                      setMaxGridCombinations(Number(e.target.value));
                    }}
                  />
                </div>
              )}
              <div className="eda-control-group">
                <label htmlFor="opt-max-duration">Max Duration (seconds)</label>
                <input
                  id="opt-max-duration"
                  type="number"
                  min={10}
                  max={methodsCatalog.hard_limits?.max_duration_seconds || 7200}
                  value={maxDurationSeconds}
                  onChange={(e) => {
                    setProfile("custom");
                    setMaxDurationSeconds(Number(e.target.value));
                  }}
                />
              </div>
              <div className="eda-control-group">
                <label htmlFor="opt-workers">CPU Workers</label>
                <input
                  id="opt-workers"
                  type="number"
                  min={1}
                  max={methodsCatalog.hard_limits?.max_cpu_workers || 8}
                  value={maxCpuWorkers}
                  onChange={(e) => setMaxCpuWorkers(Number(e.target.value))}
                />
              </div>
              <div className="eda-control-group">
                <label htmlFor="opt-seed">Random Seed</label>
                <input
                  id="opt-seed"
                  type="number"
                  min={0}
                  max={2147483647}
                  value={randomState}
                  onChange={(e) => setRandomState(Number(e.target.value))}
                />
              </div>
            </div>

            <div className="eda-controls">
              <label className="prep-col-chip">
                <input
                  type="checkbox"
                  checked={includeDefaultRef}
                  onChange={(e) => setIncludeDefaultRef(e.target.checked)}
                />
                Include Default Reference Trials (for Default vs. Optimized comparison)
              </label>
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
                  <label htmlFor="opt-baseline-strategy">Baseline Strategy</label>
                  <select
                    id="opt-baseline-strategy"
                    value={baselineStrategy}
                    onChange={(e) => setBaselineStrategy(e.target.value)}
                  >
                    {(modelCatalog.baseline_strategies || []).map((bs) => (
                      <option key={bs.id} value={bs.id}>
                        {bs.label}
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>

            <div className="eda-controls">
              <label className="prep-col-chip">
                <input
                  type="checkbox"
                  checked={earlyStoppingEnabled}
                  onChange={(e) => setEarlyStoppingEnabled(e.target.checked)}
                />
                Enable Leakage-Safe Estimator Early Stopping (boosting models only, inner train
                split)
              </label>
              <label className="prep-col-chip">
                <input
                  type="checkbox"
                  checked={pruningEnabled}
                  onChange={(e) => setPruningEnabled(e.target.checked)}
                />
                Enable Intermediate-Fold Trial Pruning (auto-disabled for TimeSeriesSplit)
              </label>
              <label className="prep-col-chip">
                <input
                  type="checkbox"
                  checked={autoRefitBest}
                  onChange={(e) => setAutoRefitBest(e.target.checked)}
                />
                Auto-Refit Best Eligible Configuration (development data only)
              </label>
            </div>

            {earlyStoppingEnabled && (
              <div className="opt-budget-grid">
                <div className="eda-control-group">
                  <label htmlFor="opt-es-val">Inner Validation Fraction (0.05 – 0.30)</label>
                  <input
                    id="opt-es-val"
                    type="number"
                    step="0.05"
                    min={0.05}
                    max={0.3}
                    value={earlyStoppingValFrac}
                    onChange={(e) => setEarlyStoppingValFrac(Number(e.target.value))}
                  />
                </div>
                <div className="eda-control-group">
                  <label htmlFor="opt-es-patience">Patience (n_iter_no_change)</label>
                  <input
                    id="opt-es-patience"
                    type="number"
                    min={3}
                    max={50}
                    value={earlyStoppingPatience}
                    onChange={(e) => setEarlyStoppingPatience(Number(e.target.value))}
                  />
                </div>
              </div>
            )}

            {pruningEnabled && (
              <div className="opt-budget-grid">
                <div className="eda-control-group">
                  <label htmlFor="opt-prune-strategy">Pruning Strategy</label>
                  <select
                    id="opt-prune-strategy"
                    value={pruningStrategy}
                    onChange={(e) => setPruningStrategy(e.target.value)}
                  >
                    <option value="median">Median Pruner</option>
                    <option value="percentile">Percentile Pruner</option>
                  </select>
                </div>
                <div className="eda-control-group">
                  <label htmlFor="opt-prune-min-trials">Warmup Completed Trials</label>
                  <input
                    id="opt-prune-min-trials"
                    type="number"
                    min={2}
                    max={50}
                    value={pruningMinTrials}
                    onChange={(e) => setPruningMinTrials(Number(e.target.value))}
                  />
                </div>
                <div className="eda-control-group">
                  <label htmlFor="opt-prune-min-steps">Minimum Folds Before Pruning</label>
                  <input
                    id="opt-prune-min-steps"
                    type="number"
                    min={1}
                    max={10}
                    value={pruningMinSteps}
                    onChange={(e) => setPruningMinSteps(Number(e.target.value))}
                  />
                </div>
              </div>
            )}

            {autoRefitBest && (
              <label className="prep-col-chip">
                <input
                  type="checkbox"
                  checked={includeValInRefit}
                  onChange={(e) => setIncludeValInRefit(e.target.checked)}
                />
                Include validation partition in refit (still strictly excludes held-out test set)
              </label>
            )}

            <div className="eda-note-box">
              <strong>Estimated Workload:</strong> Up to <strong>{upperBoundTrials}</strong>{" "}
              trials across <strong>{selectedModelIds.length}</strong> model(s) using{" "}
              <strong>{method.replaceAll("_", " ")}</strong> (capped at{" "}
              <strong>{maxDurationSeconds}s</strong>). Exact fold count is determined by your
              experiment&apos;s locked CV split.
            </div>
          </section>

          <div className="prep-step-actions">
            <button
              type="submit"
              className="btn btn-primary"
              disabled={submitting || !experimentId || selectedModelIds.length === 0}
            >
              {submitting ? "Submitting Optimization Run…" : "Start Hyperparameter Optimization"}
            </button>
          </div>
        </form>
      )}
    </main>
  );
}

export default OptimizationSetupPage;
