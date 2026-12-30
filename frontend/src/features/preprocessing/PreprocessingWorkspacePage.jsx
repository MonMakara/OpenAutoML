import { useCallback, useEffect, useState } from "react";

import {
  createPreprocessingConfiguration,
  deletePreprocessingConfiguration,
  downloadPreprocessingConfiguration,
  duplicatePreprocessingConfiguration,
  fetchPreprocessingOptions,
  fetchPreprocessingRecommendations,
  importPreprocessingConfiguration,
  listPreprocessingConfigurations,
  previewPreprocessingConfigApi,
  updatePreprocessingConfiguration,
  validatePreprocessingConfigApi,
} from "../../services/preprocessingApi.js";
import "../dataset-management/datasetManagement.css";
import "../dataset-inspection/datasetInspection.css";
import "../eda/eda.css";
import "./preprocessing.css";
import PreprocessingComparisonPanel from "./PreprocessingComparisonPanel.jsx";
import VisualPipelinePanel from "./VisualPipelinePanel.jsx";

const DEFAULT_PREP_API = {
  fetchPreprocessingOptions,
  fetchPreprocessingRecommendations,
  validatePreprocessingConfigApi,
  previewPreprocessingConfigApi,
  listPreprocessingConfigurations,
  createPreprocessingConfiguration,
  updatePreprocessingConfiguration,
  duplicatePreprocessingConfiguration,
  deletePreprocessingConfiguration,
  downloadPreprocessingConfiguration,
  importPreprocessingConfiguration,
};

const REC_BADGE = {
  safe_recommendation: { label: "Safe Recommendation", className: "prep-badge-safe" },
  exploratory_warning: { label: "Exploratory Warning", className: "prep-badge-warning" },
  potentially_destructive: {
    label: "Potentially Destructive",
    className: "prep-badge-destructive",
  },
};

function makeEmptyConfig(datasetId, checksum) {
  return {
    schema_version: "1.0",
    name: "Untitled Preprocessing Configuration",
    description: "",
    dataset_id: datasetId,
    dataset_checksum: checksum || null,
    version: 1,
    selected_features: [],
    excluded_features: [],
    target_column: null,
    steps: [],
  };
}

function PreprocessingWorkspacePage({
  datasetId,
  api = DEFAULT_PREP_API,
  renderPipelineView = null,
  renderComparisonView = null,
  extraHeaderActions = null,
}) {
  const [options, setOptions] = useState(null);
  const [recommendations, setRecommendations] = useState(null);
  const [savedConfigs, setSavedConfigs] = useState([]);
  const [activeConfigId, setActiveConfigId] = useState(null);
  const [config, setConfig] = useState(() => makeEmptyConfig(datasetId, null));
  const [mode, setMode] = useState("automatic");
  const [dirty, setDirty] = useState(false);

  const [loading, setLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState("");
  const [statusMessage, setStatusMessage] = useState("");
  const [validationResult, setValidationResult] = useState(null);
  const [previewResult, setPreviewResult] = useState(null);
  const [busyAction, setBusyAction] = useState("");

  // Manual step builder form state
  const [newOp, setNewOp] = useState("impute_median");
  const [newCols, setNewCols] = useState([]);
  const [paramText, setParamText] = useState("{}");

  const loadWorkspace = useCallback(
    async (signal) => {
      setLoading(true);
      setErrorMessage("");
      try {
        const [optsData, recsData, listData] = await Promise.all([
          api.fetchPreprocessingOptions(datasetId, { signal }),
          api.fetchPreprocessingRecommendations(datasetId, { signal }),
          api.listPreprocessingConfigurations(datasetId, { signal }),
        ]);
        setOptions(optsData);
        setRecommendations(recsData);
        setSavedConfigs(listData.items || []);
        setConfig((prev) =>
          prev.steps.length === 0 && recsData?.suggested_config
            ? {
                ...recsData.suggested_config,
                dataset_id: optsData.dataset_id,
                dataset_checksum: optsData.dataset_checksum,
              }
            : {
                ...prev,
                dataset_id: optsData.dataset_id,
                dataset_checksum: optsData.dataset_checksum,
              }
        );
      } catch (err) {
        if (err?.name === "AbortError") return;
        setErrorMessage(err?.message || "Failed to load preprocessing workspace.");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, datasetId]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadWorkspace(controller.signal);
    return () => controller.abort();
  }, [loadWorkspace]);

  // Warn user on browser unload if there are unsaved configuration changes.
  useEffect(() => {
    function handleBeforeUnload(event) {
      if (!dirty) return;
      event.preventDefault();
      event.returnValue = "";
    }
    window.addEventListener("beforeunload", handleBeforeUnload);
    return () => window.removeEventListener("beforeunload", handleBeforeUnload);
  }, [dirty]);

  function updateConfigState(updater) {
    setConfig((prev) => (typeof updater === "function" ? updater(prev) : updater));
    setDirty(true);
    setStatusMessage("");
  }

  async function handleTargetChange(nextTarget) {
    const normalized = nextTarget || null;
    updateConfigState((prev) => ({ ...prev, target_column: normalized }));
    try {
      const recs = await api.fetchPreprocessingRecommendations(datasetId, {
        targetColumn: normalized,
      });
      setRecommendations(recs);
    } catch {
      // Keep existing recommendations if refresh fails transiently.
    }
  }

  function handleAcceptRecommendation(rec) {
    if (!rec?.suggested_step) return;
    const stageOrder = options?.stage_order || {};
    const stepToAdd = { ...rec.suggested_step, enabled: true };
    updateConfigState((prev) => {
      const exists = prev.steps.some((s) => s.id === stepToAdd.id);
      const nextSteps = exists
        ? prev.steps.map((s) => (s.id === stepToAdd.id ? stepToAdd : s))
        : [...prev.steps, stepToAdd];
      nextSteps.sort(
        (a, b) => (stageOrder[a.category] ?? 999) - (stageOrder[b.category] ?? 999)
      );
      return { ...prev, steps: nextSteps };
    });
    setStatusMessage(`Added "${stepToAdd.name || stepToAdd.operation}" to pipeline.`);
  }

  function handleRejectRecommendation(rec) {
    if (!rec?.suggested_step) return;
    updateConfigState((prev) => ({
      ...prev,
      steps: prev.steps.filter((s) => s.id !== rec.suggested_step.id),
    }));
  }

  function handleAddManualStep(event) {
    event.preventDefault();
    const spec = (options?.operations || []).find((o) => o.operation === newOp);
    if (!spec) return;

    let parsedParams = {};
    try {
      parsedParams = paramText.trim() ? JSON.parse(paramText) : {};
    } catch {
      setErrorMessage("Step parameters must be valid JSON (for example, {\"multiplier\": 1.5}).");
      return;
    }

    const stageOrder = options?.stage_order || {};
    const step = {
      id: `step_${Date.now().toString(36)}`,
      category: spec.category,
      operation: spec.operation,
      columns: spec.requires_columns ? [...newCols] : [...newCols],
      params: parsedParams,
      enabled: true,
      name: spec.label,
    };

    setErrorMessage("");
    updateConfigState((prev) => {
      const nextSteps = [...prev.steps, step];
      nextSteps.sort(
        (a, b) => (stageOrder[a.category] ?? 999) - (stageOrder[b.category] ?? 999)
      );
      return { ...prev, steps: nextSteps };
    });
    setNewCols([]);
    setParamText("{}");
    setStatusMessage(`Added manual step "${spec.label}".`);
  }

  function handleToggleStep(stepId) {
    updateConfigState((prev) => ({
      ...prev,
      steps: prev.steps.map((s) => (s.id === stepId ? { ...s, enabled: !s.enabled } : s)),
    }));
  }

  function handleRemoveStep(stepId) {
    updateConfigState((prev) => ({
      ...prev,
      steps: prev.steps.filter((s) => s.id !== stepId),
    }));
  }

  function handleMoveStep(stepId, direction) {
    const stageOrder = options?.stage_order || {};
    updateConfigState((prev) => {
      const idx = prev.steps.findIndex((s) => s.id === stepId);
      const targetIdx = idx + direction;
      if (idx < 0 || targetIdx < 0 || targetIdx >= prev.steps.length) return prev;
      // Prevent invalid cross-stage reordering.
      const aStage = stageOrder[prev.steps[idx].category] ?? 0;
      const bStage = stageOrder[prev.steps[targetIdx].category] ?? 0;
      if (aStage !== bStage) {
        setErrorMessage(
          "Cannot reorder steps across different pipeline stages (dependencies must stay in order)."
        );
        return prev;
      }
      const copy = [...prev.steps];
      [copy[idx], copy[targetIdx]] = [copy[targetIdx], copy[idx]];
      return { ...prev, steps: copy };
    });
  }

  function handleResetConfig() {
    setActiveConfigId(null);
    setValidationResult(null);
    setPreviewResult(null);
    updateConfigState(makeEmptyConfig(datasetId, options?.dataset_checksum));
    setStatusMessage("Reset preprocessing configuration.");
  }

  async function handleValidate() {
    setBusyAction("validate");
    setErrorMessage("");
    try {
      const res = await api.validatePreprocessingConfigApi(datasetId, config);
      setValidationResult(res);
      setStatusMessage(
        res.valid
          ? "Configuration is valid and compatible with this dataset."
          : `Validation found ${res.errors.length} issue(s).`
      );
    } catch (err) {
      setErrorMessage(err?.message || "Validation request failed.");
    } finally {
      setBusyAction("");
    }
  }

  async function handlePreview() {
    setBusyAction("preview");
    setErrorMessage("");
    try {
      const res = await api.previewPreprocessingConfigApi(datasetId, config, { displayRows: 10 });
      setPreviewResult(res);
      setMode("comparison");
      setStatusMessage("Generated isolated exploratory before-and-after preview.");
    } catch (err) {
      setErrorMessage(err?.message || "Preview failed. Validate your configuration first.");
    } finally {
      setBusyAction("");
    }
  }

  async function handleSave() {
    setBusyAction("save");
    setErrorMessage("");
    try {
      let saved;
      if (activeConfigId) {
        saved = await api.updatePreprocessingConfiguration(activeConfigId, {
          name: config.name,
          description: config.description,
          config,
        });
      } else {
        saved = await api.createPreprocessingConfiguration(datasetId, config);
      }
      setActiveConfigId(saved.id);
      setConfig(saved.config);
      setDirty(false);
      setStatusMessage(`Saved "${saved.name}" (v${saved.version}).`);
      const listData = await api.listPreprocessingConfigurations(datasetId);
      setSavedConfigs(listData.items || []);
    } catch (err) {
      setErrorMessage(err?.message || "Failed to save preprocessing configuration.");
    } finally {
      setBusyAction("");
    }
  }

  async function handleDuplicateSaved(cfgId) {
    try {
      await api.duplicatePreprocessingConfiguration(cfgId);
      const listData = await api.listPreprocessingConfigurations(datasetId);
      setSavedConfigs(listData.items || []);
      setStatusMessage("Duplicated saved configuration.");
    } catch (err) {
      setErrorMessage(err?.message || "Failed to duplicate configuration.");
    }
  }

  async function handleDeleteSaved(cfgId) {
    try {
      await api.deletePreprocessingConfiguration(cfgId);
      if (activeConfigId === cfgId) setActiveConfigId(null);
      const listData = await api.listPreprocessingConfigurations(datasetId);
      setSavedConfigs(listData.items || []);
      setStatusMessage("Deleted saved configuration.");
    } catch (err) {
      setErrorMessage(err?.message || "Failed to delete configuration.");
    }
  }

  async function handleExportSaved(cfgId) {
    try {
      const { blob, filename } = await api.downloadPreprocessingConfiguration(cfgId);
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
    } catch (err) {
      setErrorMessage(err?.message || "Failed to export configuration.");
    }
  }

  async function handleImportJsonFile(event) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    setErrorMessage("");
    try {
      const imported = await api.importPreprocessingConfiguration(datasetId, file);
      setConfig(imported.config);
      setValidationResult(imported.validation);
      setActiveConfigId(null);
      setDirty(true);
      setMode("pipeline");
      setStatusMessage(
        imported.ready_to_save
          ? "Imported configuration validated cleanly. Review parameters and click Save Configuration."
          : "Imported configuration has compatibility issues; review validation errors before saving."
      );
    } catch (err) {
      setErrorMessage(err?.message || "Failed to import configuration.");
    }
  }

  const encodedId = encodeURIComponent(datasetId);
  const columns = options?.columns || [];
  const operations = options?.operations || [];
  const selectedOpSpec = operations.find((o) => o.operation === newOp);

  return (
    <main>
      <nav className="prep-workflow-bar" aria-label="Workflow navigation">
        <a href="#/" className="btn btn-secondary btn-sm">
          ← Datasets
        </a>
        <a href={`#/datasets/${encodedId}`} className="btn btn-secondary btn-sm">
          1. Overview &amp; Preview
        </a>
        <a href={`#/datasets/${encodedId}/eda`} className="btn btn-secondary btn-sm">
          2. EDA Workspace
        </a>
        <span className="format-pill" aria-current="page">
          3. Preprocessing
        </span>
        <a href={`#/experiments/new?datasetId=${encodedId}`} className="btn btn-primary btn-sm">
          4. ML Experiment Setup →
        </a>
      </nav>

      <header className="detail-header">
        <div>
          <div className="detail-title-row">
            <h1 className="detail-title">
              {options?.display_name
                ? `${options.display_name} — Preprocessing`
                : "Data Preprocessing & Feature Engineering"}
            </h1>
            <span className="eda-readonly-pill">Original Dataset Preserved</span>
            {dirty && <span className="prep-unsaved-badge">Unsaved Changes</span>}
          </div>
          <p className="app-subtitle">
            Configure leakage-safe preprocessing pipelines, review automatic recommendations,
            preview before-and-after impacts, and persist reusable JSON configurations.
          </p>
        </div>

        <div className="eda-header-actions">
          {extraHeaderActions && extraHeaderActions({ config, setConfig: updateConfigState, options })}
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handleValidate}
            disabled={loading || Boolean(busyAction)}
          >
            {busyAction === "validate" ? "Validating..." : "Validate"}
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handlePreview}
            disabled={loading || Boolean(busyAction)}
          >
            {busyAction === "preview" ? "Previewing..." : "Preview Changes"}
          </button>
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={handleSave}
            disabled={loading || Boolean(busyAction)}
          >
            {busyAction === "save"
              ? "Saving..."
              : activeConfigId
              ? "Update Saved Config"
              : "Save Configuration"}
          </button>
        </div>
      </header>

      {loading && (
        <section className="card" role="status" aria-live="polite">
          <p className="muted">Loading preprocessing workspace and dataset options...</p>
        </section>
      )}

      {!loading && errorMessage && (
        <div className="alert alert-error" role="alert">
          <span>{errorMessage}</span>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => loadWorkspace()}>
            Reload
          </button>
        </div>
      )}

      {!loading && statusMessage && (
        <div className="eda-sampling-banner" role="status" aria-live="polite">
          {statusMessage}
        </div>
      )}

      {!loading && options && (
        <div className="stack">
          <section className="card">
            <div className="eda-controls" aria-label="Configuration metadata">
              <div className="eda-control-group">
                <label htmlFor="prep-cfg-name">Configuration Name</label>
                <input
                  id="prep-cfg-name"
                  type="text"
                  maxLength={120}
                  value={config.name}
                  onChange={(e) => updateConfigState((p) => ({ ...p, name: e.target.value }))}
                />
              </div>

              <div className="eda-control-group">
                <label htmlFor="prep-target-col">Protected Target Column (Optional)</label>
                <select
                  id="prep-target-col"
                  value={config.target_column || ""}
                  onChange={(e) => handleTargetChange(e.target.value)}
                >
                  <option value="">None (unsupervised / not selected yet)</option>
                  {columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name} ({c.detected_type})
                    </option>
                  ))}
                </select>
              </div>

              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleResetConfig}
              >
                Reset Configuration
              </button>
            </div>

            {validationResult && (
              <div
                className={validationResult.valid ? "eda-note-box" : "eda-warning-box high"}
                role="status"
              >
                <strong>
                  {validationResult.valid
                    ? `Valid configuration (${validationResult.effective_features.length} active feature(s)).`
                    : `Validation failed (${validationResult.errors.length} error(s)):`}
                </strong>
                {!validationResult.valid && (
                  <ul>
                    {validationResult.errors.map((err, i) => (
                      <li key={i}>{err.message}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </section>

          <div className="eda-tabs" role="tablist" aria-label="Preprocessing workspace modes">
            {[
              { id: "automatic", label: "Automatic Recommendations" },
              { id: "manual", label: "Manual Step Builder" },
              { id: "pipeline", label: `Visual Pipeline (${config.steps.length})` },
              { id: "comparison", label: "Before & After Preview" },
              { id: "saved", label: `Saved Configs (${savedConfigs.length})` },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={mode === tab.id}
                className={`eda-tab-btn${mode === tab.id ? " active" : ""}`}
                onClick={() => setMode(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {mode === "automatic" && (
            <section className="card">
              <h2>Automatic Preprocessing Recommendations</h2>
              <p className="muted">{recommendations?.disclaimer}</p>

              {(recommendations?.recommendations || []).length === 0 ? (
                <p className="muted">No specific preprocessing recommendations were triggered.</p>
              ) : (
                recommendations.recommendations.map((rec) => {
                  const badge = REC_BADGE[rec.classification] || {
                    label: rec.classification,
                    className: "eda-badge-factual",
                  };
                  const isAdded = Boolean(
                    rec.suggested_step &&
                      config.steps.some((s) => s.id === rec.suggested_step.id && s.enabled)
                  );
                  return (
                    <article key={rec.id} className="prep-rec-card">
                      <div className="prep-rec-header">
                        <strong>{rec.condition}</strong>
                        <span className={`eda-badge ${badge.className}`}>{badge.label}</span>
                      </div>
                      <p>
                        <strong>Reason:</strong> {rec.reason}
                      </p>
                      <p className="muted">
                        <strong>Trade-offs:</strong> {rec.potential_disadvantages}
                      </p>
                      {rec.columns.length > 0 && (
                        <p className="muted">
                          <strong>Columns:</strong> {rec.columns.join(", ")}
                        </p>
                      )}
                      {rec.suggested_step && (
                        <div className="prep-step-actions">
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            onClick={() => handleAcceptRecommendation(rec)}
                          >
                            {isAdded ? "Accepted ✓" : "Accept Step"}
                          </button>
                          {isAdded && (
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              onClick={() => handleRejectRecommendation(rec)}
                            >
                              Remove
                            </button>
                          )}
                        </div>
                      )}
                    </article>
                  );
                })
              )}
            </section>
          )}

          {mode === "manual" && (
            <section className="card">
              <h2>Manual Transformation Step Builder</h2>
              <form onSubmit={handleAddManualStep} className="stack">
                <div className="eda-controls">
                  <div className="eda-control-group">
                    <label htmlFor="prep-manual-op">Operation</label>
                    <select
                      id="prep-manual-op"
                      value={newOp}
                      onChange={(e) => {
                        setNewOp(e.target.value);
                        setNewCols([]);
                      }}
                    >
                      {operations.map((op) => (
                        <option key={op.operation} value={op.operation}>
                          [{op.category}] {op.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="eda-control-group">
                    <label htmlFor="prep-manual-params">Parameters (JSON)</label>
                    <input
                      id="prep-manual-params"
                      type="text"
                      value={paramText}
                      onChange={(e) => setParamText(e.target.value)}
                    />
                  </div>
                </div>

                {selectedOpSpec && <p className="muted">{selectedOpSpec.description}</p>}

                <div>
                  <strong>Target Columns for This Step</strong>
                  <div className="prep-column-checks" role="group" aria-label="Select columns">
                    {columns
                      .filter((c) => c.name !== config.target_column)
                      .map((col) => {
                        const checked = newCols.includes(col.name);
                        return (
                          <label key={col.name} className="prep-col-chip">
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() =>
                                setNewCols((prev) =>
                                  checked
                                    ? prev.filter((x) => x !== col.name)
                                    : [...prev, col.name]
                                )
                              }
                            />
                            {col.name} ({col.detected_type})
                          </label>
                        );
                      })}
                  </div>
                </div>

                <div>
                  <button type="submit" className="btn btn-primary btn-sm">
                    Add Step to Pipeline
                  </button>
                </div>
              </form>
            </section>
          )}

          {mode === "pipeline" &&
            (renderPipelineView ? (
              renderPipelineView({
                config,
                validationResult,
                stageOrder: options.stage_order,
                onToggleStep: handleToggleStep,
                onRemoveStep: handleRemoveStep,
                onMoveStep: handleMoveStep,
              })
            ) : (
              <VisualPipelinePanel
                config={config}
                validationResult={validationResult}
                stageOrder={options.stage_order}
                onToggleStep={handleToggleStep}
                onRemoveStep={handleRemoveStep}
                onMoveStep={handleMoveStep}
              />
            ))}

          {mode === "comparison" &&
            (renderComparisonView ? (
              renderComparisonView({ previewResult, onRunPreview: handlePreview })
            ) : (
              <PreprocessingComparisonPanel
                previewResult={previewResult}
                onRunPreview={handlePreview}
              />
            ))}

          {mode === "saved" && (
            <section className="card">
              <div className="prep-step-head">
                <h2>Saved Preprocessing Configurations</h2>
                <label className="btn btn-secondary btn-sm">
                  Import JSON Config
                  <input
                    type="file"
                    accept=".json,application/json"
                    onChange={handleImportJsonFile}
                    style={{ display: "none" }}
                  />
                </label>
              </div>
              {savedConfigs.length === 0 ? (
                <p className="muted">No configurations saved for this dataset yet.</p>
              ) : (
                <div className="prep-saved-list">
                  {savedConfigs.map((item) => (
                    <div key={item.id} className="prep-saved-row">
                      <div>
                        <strong>{item.name}</strong>{" "}
                        <span className="format-pill">v{item.version}</span>
                        {!item.checksum_matches_dataset && (
                          <span className="prep-unsaved-badge">Dataset Checksum Changed</span>
                        )}
                      </div>
                      <div className="prep-step-actions">
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => {
                            setActiveConfigId(item.id);
                            setConfig(item.config);
                            setDirty(false);
                            setStatusMessage(`Loaded "${item.name}" (v${item.version}).`);
                          }}
                        >
                          Load
                        </button>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => handleExportSaved(item.id)}
                        >
                          Export JSON
                        </button>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => handleDuplicateSaved(item.id)}
                        >
                          Duplicate
                        </button>
                        <button
                          type="button"
                          className="btn btn-danger btn-sm"
                          onClick={() => handleDeleteSaved(item.id)}
                        >
                          Delete
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}
        </div>
      )}
    </main>
  );
}

export default PreprocessingWorkspacePage;
