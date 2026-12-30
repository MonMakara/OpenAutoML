import { useCallback, useEffect, useState } from "react";

import { fetchDatasetAnalysis } from "../../services/datasetInspectionApi.js";
import { listDatasets } from "../../services/datasetManagementApi.js";
import {
  createExperiment,
  createExperimentSnapshot,
  fetchCvStrategies,
  fetchExperiment,
  fetchExperimentSplit,
  fetchImbalanceStrategies,
  fetchMetricsCatalog,
  fetchProblemRecommendation,
  fetchProblemTypes,
  fetchResourceProfiles,
  fetchSplittingStrategies,
  generateExperimentSplit,
  listExperimentSnapshots,
  updateExperiment,
  validateExperiment,
} from "../../services/experimentsApi.js";
import { listPreprocessingConfigurations } from "../../services/preprocessingApi.js";
import CrossValidationStepPanel from "./CrossValidationStepPanel.jsx";
import ExperimentReviewPanel from "./ExperimentReviewPanel.jsx";
import MetricsImbalanceStepPanel from "./MetricsImbalanceStepPanel.jsx";
import ResourcesStepPanel from "./ResourcesStepPanel.jsx";
import SplitConfigPanel from "./SplitConfigPanel.jsx";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import "../preprocessing/preprocessing.css";
import "./experiments.css";

const WIZARD_STEPS = [
  { id: 0, key: "dataset", label: "1. Dataset" },
  { id: 1, key: "target", label: "2. Target" },
  { id: 2, key: "problem", label: "3. Problem Type" },
  { id: 3, key: "features", label: "4. Features" },
  { id: 4, key: "preprocessing", label: "5. Preprocessing" },
  { id: 5, key: "split", label: "6. Splitting" },
  { id: 6, key: "cv", label: "7. Cross-Validation" },
  { id: 7, key: "metrics", label: "8. Metrics & Imbalance" },
  { id: 8, key: "resources", label: "9. Resources" },
  { id: 9, key: "review", label: "10. Review" },
];

const DEFAULT_WIZARD_API = {
  fetchDatasets: listDatasets,
  fetchDatasetAnalysis,
  listPreprocessingConfigurations,
  fetchProblemTypes,
  fetchMetricsCatalog,
  fetchSplittingStrategies,
  fetchCvStrategies,
  fetchImbalanceStrategies,
  fetchResourceProfiles,
  fetchProblemRecommendation,
  createExperiment,
  fetchExperiment,
  updateExperiment,
  validateExperiment,
  generateExperimentSplit,
  fetchExperimentSplit,
  createExperimentSnapshot,
  listExperimentSnapshots,
};

function makeInitialConfig() {
  return {
    schema_version: "1.0",
    name: "New ML Experiment",
    description: "",
    target_column: "",
    problem_type: "binary_classification",
    missing_target_policy: "error",
    selected_features: [],
    excluded_features: [],
    preprocessing_config_id: null,
    split: {
      mode: "train_test",
      strategy: "stratified",
      train_size: 0.8,
      validation_size: 0.0,
      test_size: 0.2,
      shuffle: true,
      random_state: 42,
      group_column: null,
      time_column: null,
      temporal_gap: 0,
      include_split_columns_as_features: false,
    },
    cross_validation: {
      enabled: true,
      strategy: "stratified_kfold",
      n_splits: 5,
      n_repeats: 1,
      shuffle: true,
      random_state: 42,
      gap: 0,
    },
    metrics: {
      primary_metric: "f1",
      additional_metrics: ["roc_auc"],
      averaging: "binary",
      positive_label: null,
    },
    imbalance: {
      strategy: "none",
      sampling_strategy: "auto",
      k_neighbors: 5,
    },
    resources: {
      profile: "balanced",
      max_training_duration_seconds: 300,
      max_cpu_workers: 2,
      memory_budget_mb: 2048,
      max_candidate_models: 5,
      deterministic_mode: true,
    },
    random_state: 42,
  };
}

function ExperimentWizardPage({
  experimentId = null,
  initialDatasetId = null,
  api = DEFAULT_WIZARD_API,
  renderSplitStep = null,
  renderCvStep = null,
  renderMetricsStep = null,
  renderResourcesStep = null,
  renderReviewStep = null,
}) {
  const [stepIdx, setStepIdx] = useState(0);
  const [uiMode, setUiMode] = useState("beginner");
  const [activeExpId, setActiveExpId] = useState(experimentId);
  const [datasetId, setDatasetId] = useState(initialDatasetId || "");
  const [datasets, setDatasets] = useState([]);
  const [columns, setColumns] = useState([]);
  const [prepConfigs, setPrepConfigs] = useState([]);
  const [catalogs, setCatalogs] = useState({
    problemTypes: { supported: [], unsupported: [] },
    metrics: [],
    splits: { strategies: [] },
    cv: { strategies: [], note: "" },
    imbalance: { strategies: [], integration_rules: [] },
    resources: { profiles: [], disclaimer: "" },
  });
  const [config, setConfig] = useState(() => makeInitialConfig());
  const [recommendation, setRecommendation] = useState(null);
  const [validationResult, setValidationResult] = useState(null);
  const [splitManifest, setSplitManifest] = useState(null);
  const [snapshots, setSnapshots] = useState([]);
  const [dirty, setDirty] = useState(false);
  const [loading, setLoading] = useState(true);
  const [busyAction, setBusyAction] = useState("");
  const [error, setError] = useState("");
  const [statusMsg, setStatusMsg] = useState("");

  const loadInitialData = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const [dsList, pTypes, metricsData, splitData, cvData, imbData, resData] =
          await Promise.all([
            api.fetchDatasets({ limit: 100, offset: 0, signal }),
            api.fetchProblemTypes({ signal }),
            api.fetchMetricsCatalog(null, { signal }),
            api.fetchSplittingStrategies({ signal }),
            api.fetchCvStrategies({ signal }),
            api.fetchImbalanceStrategies({ signal }),
            api.fetchResourceProfiles({ signal }),
          ]);
        setDatasets(dsList.items || []);
        setCatalogs({
          problemTypes: pTypes,
          metrics: metricsData.metrics || [],
          splits: splitData,
          cv: cvData,
          imbalance: imbData,
          resources: resData,
        });

        if (experimentId) {
          const exp = await api.fetchExperiment(experimentId, { signal });
          setActiveExpId(exp.id);
          setDatasetId(exp.dataset_id);
          setConfig(exp.config);
          setDirty(false);
          try {
            const [sp, snaps] = await Promise.all([
              api.fetchExperimentSplit(exp.id, { signal }).catch(() => null),
              api.listExperimentSnapshots(exp.id, { signal }).catch(() => []),
            ]);
            setSplitManifest(sp);
            setSnapshots(snaps || []);
          } catch {
            // Optional split/snapshots may not exist yet.
          }
        } else if (!initialDatasetId && (dsList.items || []).length > 0) {
          setDatasetId(dsList.items[0].id);
        }
      } catch (err) {
        if (err?.name === "AbortError") return;
        setError(err?.message || "Failed to initialize experiment wizard.");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, experimentId, initialDatasetId]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadInitialData(controller.signal);
    return () => controller.abort();
  }, [loadInitialData]);

  // Load dataset columns & saved preprocessing configs when datasetId changes.
  useEffect(() => {
    if (!datasetId) {
      setColumns([]);
      setPrepConfigs([]);
      return;
    }
    const controller = new AbortController();
    async function loadDatasetContext() {
      try {
        const [analysis, preps] = await Promise.all([
          api.fetchDatasetAnalysis(datasetId, { signal: controller.signal }),
          api.listPreprocessingConfigurations(datasetId, { signal: controller.signal }),
        ]);
        const cols = analysis.columns || [];
        setColumns(cols);
        setPrepConfigs(preps.items || []);
        setConfig((prev) =>
          !prev.target_column && cols.length > 0
            ? { ...prev, target_column: cols[cols.length - 1].name }
            : prev
        );
      } catch (err) {
        if (err?.name !== "AbortError") {
          setError(err?.message || "Failed to load selected dataset details.");
        }
      }
    }
    loadDatasetContext();
    return () => controller.abort();
  }, [api, datasetId]);

  // Fetch problem recommendation when target_column changes.
  useEffect(() => {
    if (!datasetId || !config.target_column) {
      setRecommendation(null);
      return;
    }
    const controller = new AbortController();
    api
      .fetchProblemRecommendation(datasetId, config.target_column, { signal: controller.signal })
      .then((rec) => setRecommendation(rec))
      .catch(() => {
        if (!controller.signal.aborted) setRecommendation(null);
      });
    return () => controller.abort();
  }, [api, datasetId, config.target_column]);

  useEffect(() => {
    function handleUnload(e) {
      if (!dirty) return;
      e.preventDefault();
      e.returnValue = "";
    }
    window.addEventListener("beforeunload", handleUnload);
    return () => window.removeEventListener("beforeunload", handleUnload);
  }, [dirty]);

  function updateConfig(updater) {
    setConfig((prev) => (typeof updater === "function" ? updater(prev) : updater));
    setDirty(true);
    setStatusMsg("");
  }

  function handleConfirmProblemType(nextType) {
    updateConfig((prev) => {
      const isReg = nextType === "regression";
      return {
        ...prev,
        problem_type: nextType,
        split: {
          ...prev.split,
          strategy: isReg && prev.split.strategy === "stratified" ? "random" : prev.split.strategy,
        },
        cross_validation: {
          ...prev.cross_validation,
          strategy: isReg ? "kfold" : "stratified_kfold",
        },
        metrics: isReg
          ? { primary_metric: "rmse", additional_metrics: ["mae", "r2"], averaging: null, positive_label: null }
          : nextType === "multiclass_classification"
          ? { primary_metric: "f1", additional_metrics: ["balanced_accuracy"], averaging: "weighted", positive_label: null }
          : { primary_metric: "f1", additional_metrics: ["roc_auc"], averaging: "binary", positive_label: null },
        imbalance: isReg ? { ...prev.imbalance, strategy: "none" } : prev.imbalance,
      };
    });
  }

  async function saveDraftAndGetId() {
    if (!datasetId || !config.target_column) {
      throw new Error("Select a dataset and target column before saving.");
    }
    if (activeExpId) {
      const updated = await api.updateExperiment(activeExpId, {
        name: config.name,
        description: config.description,
        config,
      });
      setConfig(updated.config);
      setDirty(false);
      return updated.id;
    }
    const created = await api.createExperiment(datasetId, config);
    setActiveExpId(created.id);
    setConfig(created.config);
    setDirty(false);
    return created.id;
  }

  async function handleSaveDraft() {
    setBusyAction("save");
    setError("");
    try {
      const id = await saveDraftAndGetId();
      setStatusMsg(`Saved experiment draft (ID: ${id.slice(0, 8)}…).`);
    } catch (err) {
      setError(err?.message || "Failed to save experiment draft.");
    } finally {
      setBusyAction("");
    }
  }

  async function handleValidateReadiness() {
    setBusyAction("validate");
    setError("");
    try {
      const id = await saveDraftAndGetId();
      const res = await api.validateExperiment(id);
      setValidationResult(res);
      setStatusMsg(
        res.ready_for_training
          ? "Experiment ready for model training."
          : `Validation found ${res.errors.length} blocking error(s).`
      );
    } catch (err) {
      setError(err?.message || "Validation failed.");
    } finally {
      setBusyAction("");
    }
  }

  async function handleGenerateSplit() {
    setBusyAction("split");
    setError("");
    try {
      const id = await saveDraftAndGetId();
      const split = await api.generateExperimentSplit(id);
      setSplitManifest(split);
      setStatusMsg(
        `Generated reproducible ${split.strategy} split (${split.train_count} train / ${split.validation_count} val / ${split.test_count} test).`
      );
    } catch (err) {
      setError(err?.message || "Split generation failed.");
    } finally {
      setBusyAction("");
    }
  }

  async function handleCreateSnapshot() {
    setBusyAction("snapshot");
    setError("");
    try {
      const id = await saveDraftAndGetId();
      const snap = await api.createExperimentSnapshot(id);
      setSnapshots((prev) => [snap, ...prev]);
      setStatusMsg(`Created immutable configuration snapshot (${snap.snapshot_sha256.slice(0, 12)}…).`);
    } catch (err) {
      setError(err?.message || "Failed to create snapshot.");
    } finally {
      setBusyAction("");
    }
  }

  const featureCandidates = columns.filter((c) => c.name !== config.target_column);
  const effectiveSelected =
    config.selected_features.length > 0
      ? config.selected_features
      : featureCandidates
          .map((c) => c.name)
          .filter((name) => !config.excluded_features.includes(name));

  return (
    <main>
      <nav className="prep-workflow-bar" aria-label="Experiment wizard navigation">
        <a href="#/" className="btn btn-secondary btn-sm">
          ← Datasets
        </a>
        <a href="#/experiments" className="btn btn-secondary btn-sm">
          ← All Experiments
        </a>
      </nav>

      <header className="detail-header">
        <div>
          <div className="detail-title-row">
            <h1 className="detail-title">
              {activeExpId ? `Edit Experiment — ${config.name}` : "Guided ML Experiment Setup"}
            </h1>
            {dirty && <span className="prep-unsaved-badge">Unsaved Draft</span>}
          </div>
          <p className="app-subtitle">
            Configure a reproducible, leakage-safe machine learning experiment step by step.
          </p>
        </div>

        <div className="eda-header-actions">
          <div className="exp-mode-toggle" role="group" aria-label="Wizard complexity mode">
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
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handleSaveDraft}
            disabled={loading || Boolean(busyAction)}
          >
            {busyAction === "save" ? "Saving..." : "Save Draft"}
          </button>
        </div>
      </header>

      {loading && (
        <section className="card" role="status">
          <p className="muted">Loading experiment setup wizard...</p>
        </section>
      )}

      {!loading && error && (
        <div className="alert alert-error" role="alert">
          <span>{error}</span>
        </div>
      )}

      {!loading && statusMsg && (
        <div className="eda-sampling-banner" role="status">
          {statusMsg}
        </div>
      )}

      {!loading && (
        <>
          <div className="exp-wizard-steps" role="tablist" aria-label="Experiment setup steps">
            {WIZARD_STEPS.map((s) => (
              <button
                key={s.key}
                type="button"
                role="tab"
                aria-selected={stepIdx === s.id}
                className={`exp-wizard-step-btn${stepIdx === s.id ? " active" : ""}`}
                onClick={() => setStepIdx(s.id)}
              >
                {s.label}
              </button>
            ))}
          </div>

          <section className="card">
            {stepIdx === 0 && (
              <div className="stack">
                <h2>Step 1: Select Dataset &amp; Experiment Name</h2>
                <div className="eda-controls">
                  <div className="eda-control-group">
                    <label htmlFor="exp-name-input">Experiment Name</label>
                    <input
                      id="exp-name-input"
                      type="text"
                      maxLength={120}
                      value={config.name}
                      onChange={(e) => updateConfig((p) => ({ ...p, name: e.target.value }))}
                    />
                  </div>
                  <div className="eda-control-group">
                    <label htmlFor="exp-dataset-select">Dataset</label>
                    <select
                      id="exp-dataset-select"
                      value={datasetId}
                      disabled={Boolean(activeExpId)}
                      onChange={(e) => {
                        setDatasetId(e.target.value);
                        updateConfig((p) => ({
                          ...p,
                          target_column: "",
                          selected_features: [],
                          excluded_features: [],
                          preprocessing_config_id: null,
                        }));
                      }}
                    >
                      <option value="">Select a dataset…</option>
                      {datasets.map((ds) => (
                        <option key={ds.id} value={ds.id}>
                          {ds.display_name} ({ds.row_count ?? "?"} rows × {ds.column_count ?? "?"} cols)
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              </div>
            )}

            {stepIdx === 1 && (
              <div className="stack">
                <h2>Step 2: Choose Target Column</h2>
                <div className="eda-controls">
                  <div className="eda-control-group">
                    <label htmlFor="exp-target-select">Target Column</label>
                    <select
                      id="exp-target-select"
                      value={config.target_column}
                      onChange={(e) =>
                        updateConfig((p) => ({
                          ...p,
                          target_column: e.target.value,
                          selected_features: p.selected_features.filter((c) => c !== e.target.value),
                        }))
                      }
                    >
                      <option value="">Choose target…</option>
                      {columns.map((c) => (
                        <option key={c.name} value={c.name}>
                          {c.name} ({c.detected_type} · {c.missing_count} missing)
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="eda-control-group">
                    <label htmlFor="exp-missing-target-policy">Missing Target Policy</label>
                    <select
                      id="exp-missing-target-policy"
                      value={config.missing_target_policy}
                      onChange={(e) =>
                        updateConfig((p) => ({ ...p, missing_target_policy: e.target.value }))
                      }
                    >
                      <option value="error">Block if missing targets exist (strict)</option>
                      <option value="drop_rows">Explicitly exclude rows with missing targets</option>
                    </select>
                  </div>
                </div>
                {recommendation && (
                  <div className="eda-note-box">
                    <strong>Suggested Problem Type (requires confirmation):</strong>{" "}
                    {recommendation.recommended_problem_type
                      ? recommendation.recommended_problem_type.replaceAll("_", " ")
                      : "Needs manual review"}
                    <ul>
                      {(recommendation.supporting_evidence || []).map((ev, i) => (
                        <li key={i}>{ev}</li>
                      ))}
                    </ul>
                    {(recommendation.warnings || []).map((w, i) => (
                      <div key={i} className="eda-warning-box">
                        {w}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {stepIdx === 2 && (
              <div className="stack">
                <h2>Step 3: Confirm ML Problem Type</h2>
                <p className="muted">
                  Confirm the supervised task type explicitly. Numeric integer targets can
                  represent either discrete classes or continuous quantities.
                </p>
                <div className="eda-controls">
                  <div className="eda-control-group">
                    <label htmlFor="exp-problem-select">Confirmed Problem Type</label>
                    <select
                      id="exp-problem-select"
                      value={config.problem_type}
                      onChange={(e) => handleConfirmProblemType(e.target.value)}
                    >
                      {(catalogs.problemTypes.supported || []).map((pt) => (
                        <option key={pt.id} value={pt.id}>
                          {pt.label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
                {recommendation?.alternative_interpretations?.length > 0 && (
                  <div className="eda-note-box">
                    {recommendation.alternative_interpretations.join(" ")}
                  </div>
                )}
              </div>
            )}

            {stepIdx === 3 && (
              <div className="stack">
                <h2>Step 4: Select Input Features</h2>
                <p className="muted">
                  Target column <strong>{config.target_column || "—"}</strong> is automatically
                  protected and excluded from input features.
                </p>
                <div className="prep-step-actions">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() =>
                      updateConfig((p) => ({
                        ...p,
                        selected_features: featureCandidates.map((c) => c.name),
                        excluded_features: [],
                      }))
                    }
                  >
                    Select All Compatible
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() =>
                      updateConfig((p) => ({
                        ...p,
                        selected_features: [],
                        excluded_features: [],
                      }))
                    }
                  >
                    Restore Defaults
                  </button>
                </div>
                <div className="prep-column-checks" role="group" aria-label="Input features">
                  {featureCandidates.map((col) => {
                    const checked = effectiveSelected.includes(col.name);
                    return (
                      <label key={col.name} className="prep-col-chip">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => {
                            const next = checked
                              ? effectiveSelected.filter((x) => x !== col.name)
                              : [...effectiveSelected, col.name];
                            updateConfig((p) => ({
                              ...p,
                              selected_features: next,
                              excluded_features: featureCandidates
                                .map((c) => c.name)
                                .filter((name) => !next.includes(name)),
                            }));
                          }}
                        />
                        {col.name} ({col.detected_type})
                      </label>
                    );
                  })}
                </div>
              </div>
            )}

            {stepIdx === 4 && (
              <div className="stack">
                <h2>Step 5: Select Preprocessing Configuration</h2>
                <div className="eda-controls">
                  <div className="eda-control-group">
                    <label htmlFor="exp-prep-select">Saved Preprocessing Configuration</label>
                    <select
                      id="exp-prep-select"
                      value={config.preprocessing_config_id || ""}
                      onChange={(e) =>
                        updateConfig((p) => ({
                          ...p,
                          preprocessing_config_id: e.target.value || null,
                        }))
                      }
                    >
                      <option value="">None (use dataset as-is)</option>
                      {prepConfigs.map((pc) => (
                        <option key={pc.id} value={pc.id}>
                          {pc.name} (v{pc.version})
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
                <p className="muted">
                  During future training, preprocessing fits strictly inside each training split or
                  CV training fold—never on validation or test data.
                </p>
              </div>
            )}

            {stepIdx === 5 &&
              (renderSplitStep ? (
                renderSplitStep({
                  config,
                  updateConfig,
                  columns,
                  catalogs,
                  uiMode,
                  splitManifest,
                  busyAction,
                  onGenerateSplit: handleGenerateSplit,
                })
              ) : (
                <SplitConfigPanel
                  config={config}
                  updateConfig={updateConfig}
                  columns={columns}
                  catalogs={catalogs}
                  uiMode={uiMode}
                  splitManifest={splitManifest}
                  busyAction={busyAction}
                  onGenerateSplit={handleGenerateSplit}
                />
              ))}

            {stepIdx === 6 &&
              (renderCvStep ? (
                renderCvStep({ config, updateConfig, catalogs, uiMode })
              ) : (
                <CrossValidationStepPanel
                  config={config}
                  updateConfig={updateConfig}
                  catalogs={catalogs}
                  uiMode={uiMode}
                />
              ))}

            {stepIdx === 7 &&
              (renderMetricsStep ? (
                renderMetricsStep({ config, updateConfig, catalogs, uiMode, recommendation })
              ) : (
                <MetricsImbalanceStepPanel
                  config={config}
                  updateConfig={updateConfig}
                  catalogs={catalogs}
                  uiMode={uiMode}
                />
              ))}

            {stepIdx === 8 &&
              (renderResourcesStep ? (
                renderResourcesStep({ config, updateConfig, catalogs, uiMode })
              ) : (
                <ResourcesStepPanel
                  config={config}
                  updateConfig={updateConfig}
                  catalogs={catalogs}
                  uiMode={uiMode}
                />
              ))}

            {stepIdx === 9 &&
              (renderReviewStep ? (
                renderReviewStep({
                  config,
                  datasetId,
                  datasets,
                  prepConfigs,
                  effectiveSelected,
                  splitManifest,
                  validationResult,
                  snapshots,
                  busyAction,
                  onJumpToStep: setStepIdx,
                  onValidate: handleValidateReadiness,
                  onSaveDraft: handleSaveDraft,
                  onCreateSnapshot: handleCreateSnapshot,
                })
              ) : (
                <ExperimentReviewPanel
                  config={config}
                  datasetId={datasetId}
                  datasets={datasets}
                  prepConfigs={prepConfigs}
                  effectiveSelected={effectiveSelected}
                  splitManifest={splitManifest}
                  validationResult={validationResult}
                  snapshots={snapshots}
                  busyAction={busyAction}
                  onJumpToStep={setStepIdx}
                  onValidate={handleValidateReadiness}
                  onSaveDraft={handleSaveDraft}
                  onCreateSnapshot={handleCreateSnapshot}
                />
              ))}

            <div className="exp-wizard-nav">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={stepIdx === 0}
                onClick={() => setStepIdx((i) => Math.max(0, i - 1))}
              >
                ← Previous
              </button>
              <span className="muted">
                Step {stepIdx + 1} of {WIZARD_STEPS.length}
              </span>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={stepIdx === WIZARD_STEPS.length - 1}
                onClick={() => setStepIdx((i) => Math.min(WIZARD_STEPS.length - 1, i + 1))}
              >
                Next →
              </button>
            </div>
          </section>
        </>
      )}
    </main>
  );
}

export default ExperimentWizardPage;
