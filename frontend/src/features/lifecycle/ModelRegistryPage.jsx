import { useCallback, useEffect, useState } from "react";

import {
  buildModelCardMarkdownUrl,
  createRegisteredModel,
  getModelCard,
  getRegisteredModel,
  listRegisteredModels,
  registerModelVersion,
  transitionModelVersionLifecycle,
  updateModelVersionNotes,
  verifyModelVersionIntegrity,
} from "../../services/lifecycleApi.js";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import ModelExportPanel from "../inference/ModelExportPanel.jsx";
import LineageGraphPanel from "./LineageGraphPanel.jsx";
import "./lifecycle.css";

const DEFAULT_API = {
  listRegisteredModels,
  createRegisteredModel,
  getRegisteredModel,
  registerModelVersion,
  transitionModelVersionLifecycle,
  updateModelVersionNotes,
  verifyModelVersionIntegrity,
  getModelCard,
};

function ModelRegistryPage({ api = DEFAULT_API, renderLineagePanel }) {
  const [models, setModels] = useState([]);
  const [search, setSearch] = useState("");
  const [problemTypeFilter, setProblemTypeFilter] = useState("");
  const [includeArchived, setIncludeArchived] = useState(false);
  const [selectedModel, setSelectedModel] = useState(null);
  const [selectedVersion, setSelectedVersion] = useState(null);
  const [exportVersion, setExportVersion] = useState(null);
  const [modelCard, setModelCard] = useState(null);
  const [integrity, setIntegrity] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  // Create model form
  const [newName, setNewName] = useState("");
  const [newProblemType, setNewProblemType] = useState("binary_classification");
  const [newTarget, setNewTarget] = useState("");
  const [newDesc, setNewDesc] = useState("");
  const [initialArtifactId, setInitialArtifactId] = useState("");
  const [initialArtifactSource, setInitialArtifactSource] = useState("training");

  // Register new version form
  const [verArtifactId, setVerArtifactId] = useState("");
  const [verArtifactSource, setVerArtifactSource] = useState("training");
  const [verDesc, setVerDesc] = useState("");

  // User-provided model card descriptions
  const [intendedUse, setIntendedUse] = useState("");
  const [userLimitations, setUserLimitations] = useState("");

  const loadModels = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const res = await api.listRegisteredModels(
          {
            search: search.trim() || undefined,
            problem_type: problemTypeFilter || undefined,
            include_archived: includeArchived,
          },
          { signal }
        );
        if (!signal?.aborted) {
          setModels(res?.items || []);
        }
      } catch (err) {
        if (err?.name === "AbortError") return;
        setError(err?.message || "Failed to load registered models.");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, includeArchived, problemTypeFilter, search]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadModels(controller.signal);
    return () => controller.abort();
  }, [loadModels]);

  async function selectModel(modelId) {
    setError("");
    setNotice("");
    setModelCard(null);
    setIntegrity(null);
    try {
      const detail = await api.getRegisteredModel(modelId);
      setSelectedModel(detail);
      const latest = detail.versions?.[0] || detail.latest_version || null;
      setSelectedVersion(latest);
      if (latest) {
        setIntendedUse(latest.intended_use || "");
        setUserLimitations(latest.user_limitations || "");
      }
    } catch (err) {
      setError(err?.message || "Failed to load model details.");
    }
  }

  async function handleCreateModel(e) {
    e.preventDefault();
    if (!newName.trim() || !newTarget.trim()) return;
    setError("");
    setNotice("");
    try {
      const created = await api.createRegisteredModel({
        name: newName.trim(),
        problem_type: newProblemType,
        target_column: newTarget.trim(),
        description: newDesc.trim(),
        initial_artifact_id: initialArtifactId.trim() || null,
        initial_artifact_source: initialArtifactSource,
      });
      setNewName("");
      setNewTarget("");
      setNewDesc("");
      setInitialArtifactId("");
      setNotice(`Registered model '${created.name}' created.`);
      await loadModels();
      await selectModel(created.id);
    } catch (err) {
      setError(err?.message || "Failed to register model.");
    }
  }

  async function handleRegisterVersion(e) {
    e.preventDefault();
    if (!selectedModel || !verArtifactId.trim()) return;
    setError("");
    setNotice("");
    try {
      const created = await api.registerModelVersion(selectedModel.id, {
        artifact_id: verArtifactId.trim(),
        artifact_source: verArtifactSource,
        description: verDesc.trim(),
      });
      setVerArtifactId("");
      setVerDesc("");
      setNotice(`Registered immutable version v${created.version_number} (zero-copy reference).`);
      await selectModel(selectedModel.id);
      await loadModels();
    } catch (err) {
      setError(err?.message || "Failed to register model version.");
    }
  }

  async function handleTransition(versionId, targetState) {
    setError("");
    setNotice("");
    try {
      const updated = await api.transitionModelVersionLifecycle(versionId, {
        target_state: targetState,
        reason: `Explicitly transitioned to ${targetState} in Model Registry`,
      });
      setNotice(
        `Version v${updated.version_number} transitioned to '${updated.lifecycle_state}'.`
      );
      if (selectedModel) await selectModel(selectedModel.id);
      await loadModels();
    } catch (err) {
      setError(err?.message || "Lifecycle transition failed.");
    }
  }

  async function handleVerifyIntegrity(versionId) {
    setError("");
    try {
      const res = await api.verifyModelVersionIntegrity(versionId);
      setIntegrity(res);
    } catch (err) {
      setError(err?.message || "Integrity verification failed.");
    }
  }

  async function handleLoadModelCard(versionId) {
    setError("");
    try {
      const card = await api.getModelCard(versionId);
      setModelCard(card);
    } catch (err) {
      setError(err?.message || "Failed to load model card.");
    }
  }

  async function handleSaveNotes(e) {
    e.preventDefault();
    if (!selectedVersion) return;
    setError("");
    setNotice("");
    try {
      const updated = await api.updateModelVersionNotes(selectedVersion.id, {
        intended_use: intendedUse,
        user_limitations: userLimitations,
      });
      setSelectedVersion(updated);
      setNotice("Saved user-provided intended use and limitations.");
      if (modelCard) await handleLoadModelCard(selectedVersion.id);
    } catch (err) {
      setError(err?.message || "Failed to update model version notes.");
    }
  }

  return (
    <main>
      <nav className="detail-nav" aria-label="Model registry navigation">
        <a href="#/" className="btn btn-secondary btn-sm">
          ← Dashboard
        </a>
        <a href="#/experiments" className="btn btn-secondary btn-sm">
          ML Experiments
        </a>
        <a href="#/evaluations" className="btn btn-secondary btn-sm">
          Evaluations
        </a>
        <a href="#/reproducibility" className="btn btn-secondary btn-sm">
          Reproducibility
        </a>
        <a href="#/predictions" className="btn btn-secondary btn-sm">
          Predictions
        </a>
      </nav>

      <header className="detail-header">
        <div>
          <h1 className="detail-title">Model Registry</h1>
          <p className="app-subtitle">
            Organize compatible fitted models produced inside OpenAutoML with immutable versions,
            SHA-256 verification, lifecycle labels, and structured Model Cards.
          </p>
        </div>
      </header>

      <div className="lifecycle-notice" role="note">
        <strong>Local Governance Notice:</strong> Lifecycle labels (<code>candidate</code>,{" "}
        <code>validated</code>, <code>preferred</code>, <code>archived</code>) organize local
        models and do <strong>NOT</strong> imply automated production deployment approval. External
        model binary uploads are disabled for security.
      </div>

      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}
      {notice && (
        <div className="lifecycle-notice" role="status">
          {notice}
        </div>
      )}

      <section className="card">
        <h2>Register New Model</h2>
        <form className="lifecycle-form-row" onSubmit={handleCreateModel}>
          <div className="lifecycle-form-field">
            <label htmlFor="rm-name">Model Name</label>
            <input
              id="rm-name"
              type="text"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              placeholder="e.g. Customer Churn Classifier"
              required
            />
          </div>
          <div className="lifecycle-form-field">
            <label htmlFor="rm-problem">Problem Type</label>
            <select
              id="rm-problem"
              value={newProblemType}
              onChange={(e) => setNewProblemType(e.target.value)}
            >
              <option value="binary_classification">Binary Classification</option>
              <option value="multiclass_classification">Multiclass Classification</option>
              <option value="regression">Regression</option>
            </select>
          </div>
          <div className="lifecycle-form-field">
            <label htmlFor="rm-target">Target Column</label>
            <input
              id="rm-target"
              type="text"
              value={newTarget}
              onChange={(e) => setNewTarget(e.target.value)}
              placeholder="e.g. churn"
              required
            />
          </div>
          <div className="lifecycle-form-field">
            <label htmlFor="rm-art-id">Initial Trusted Artifact ID (optional)</label>
            <input
              id="rm-art-id"
              type="text"
              value={initialArtifactId}
              onChange={(e) => setInitialArtifactId(e.target.value)}
              placeholder="Existing Training/Optimization Artifact UUID"
            />
          </div>
          <div className="lifecycle-form-field" style={{ maxWidth: 160 }}>
            <label htmlFor="rm-art-src">Artifact Source</label>
            <select
              id="rm-art-src"
              value={initialArtifactSource}
              onChange={(e) => setInitialArtifactSource(e.target.value)}
            >
              <option value="training">Training</option>
              <option value="optimization">Optimization</option>
            </select>
          </div>
          <button type="submit" className="btn btn-primary btn-sm">
            Create Registered Model
          </button>
        </form>
      </section>

      <section className="card">
        <div className="lifecycle-form-row">
          <div className="lifecycle-form-field">
            <label htmlFor="rm-search">Search Models</label>
            <input
              id="rm-search"
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter by model name or description"
            />
          </div>
          <div className="lifecycle-form-field" style={{ maxWidth: 220 }}>
            <label htmlFor="rm-filter-problem">Problem Type</label>
            <select
              id="rm-filter-problem"
              value={problemTypeFilter}
              onChange={(e) => setProblemTypeFilter(e.target.value)}
            >
              <option value="">All Tasks</option>
              <option value="binary_classification">Binary Classification</option>
              <option value="multiclass_classification">Multiclass Classification</option>
              <option value="regression">Regression</option>
            </select>
          </div>
          <label style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
            <input
              type="checkbox"
              checked={includeArchived}
              onChange={(e) => setIncludeArchived(e.target.checked)}
            />
            Show archived
          </label>
        </div>

        {loading && <p className="muted">Loading registered models...</p>}
        {!loading && models.length === 0 && (
          <p className="muted">No registered models match the current filter.</p>
        )}
        {!loading && models.length > 0 && (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Model Name</th>
                  <th scope="col">Problem</th>
                  <th scope="col">Target</th>
                  <th scope="col">Versions</th>
                  <th scope="col">Preferred</th>
                  <th scope="col">Action</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m) => (
                  <tr key={m.id}>
                    <td>
                      <strong>{m.name}</strong>
                    </td>
                    <td>{m.problem_type.replaceAll("_", " ")}</td>
                    <td>{m.target_column}</td>
                    <td>{m.version_count}</td>
                    <td>
                      {m.preferred_version ? (
                        <span className="lifecycle-pill lifecycle-pill-preferred">
                          v{m.preferred_version.version_number}
                        </span>
                      ) : (
                        <span className="muted">None</span>
                      )}
                    </td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        onClick={() => selectModel(m.id)}
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {selectedModel && (
        <section className="card">
          <h2>
            {selectedModel.name} — Versions ({selectedModel.version_count})
          </h2>

          <form className="lifecycle-form-row" onSubmit={handleRegisterVersion}>
            <div className="lifecycle-form-field">
              <label htmlFor="mv-art-id">Add Compatible Artifact Version</label>
              <input
                id="mv-art-id"
                type="text"
                value={verArtifactId}
                onChange={(e) => setVerArtifactId(e.target.value)}
                placeholder="Trusted Training/Optimization Artifact UUID"
                required
              />
            </div>
            <div className="lifecycle-form-field" style={{ maxWidth: 160 }}>
              <label htmlFor="mv-art-src">Source</label>
              <select
                id="mv-art-src"
                value={verArtifactSource}
                onChange={(e) => setVerArtifactSource(e.target.value)}
              >
                <option value="training">Training</option>
                <option value="optimization">Optimization</option>
              </select>
            </div>
            <div className="lifecycle-form-field">
              <label htmlFor="mv-desc">Version Note</label>
              <input
                id="mv-desc"
                type="text"
                value={verDesc}
                onChange={(e) => setVerDesc(e.target.value)}
                placeholder="What changed in this version?"
              />
            </div>
            <button type="submit" className="btn btn-primary btn-sm">
              Register Version
            </button>
          </form>

          {(selectedModel.versions || []).length > 0 && (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Version</th>
                    <th scope="col">Algorithm</th>
                    <th scope="col">State</th>
                    <th scope="col">Artifact SHA-256</th>
                    <th scope="col">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {(selectedModel.versions || []).map((v) => (
                    <tr key={v.id}>
                      <td>
                        <strong>v{v.version_number}</strong>
                      </td>
                      <td>{v.model_display_name || v.model_id}</td>
                      <td>
                        <span className={`lifecycle-pill lifecycle-pill-${v.lifecycle_state}`}>
                          {v.lifecycle_state}
                        </span>
                      </td>
                      <td>
                        <code>{v.artifact_checksum?.slice(0, 12)}</code>
                      </td>
                      <td>
                        <div className="prep-step-actions">
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => {
                              setSelectedVersion(v);
                              setIntendedUse(v.intended_use || "");
                              setUserLimitations(v.user_limitations || "");
                              handleLoadModelCard(v.id);
                            }}
                          >
                            Model Card
                          </button>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => setExportVersion(v)}
                          >
                            Export & Examples
                          </button>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => handleVerifyIntegrity(v.id)}
                          >
                            Verify SHA-256
                          </button>
                          {v.lifecycle_state === "candidate" && (
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              onClick={() => handleTransition(v.id, "validated")}
                            >
                              Mark Validated
                            </button>
                          )}
                          {v.lifecycle_state !== "preferred" && v.lifecycle_state !== "archived" && (
                            <button
                              type="button"
                              className="btn btn-primary btn-sm"
                              onClick={() => handleTransition(v.id, "preferred")}
                            >
                              Set Preferred
                            </button>
                          )}
                          {v.lifecycle_state !== "archived" && (
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              onClick={() => handleTransition(v.id, "archived")}
                            >
                              Archive
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {integrity && (
            <div className="lifecycle-notice" role="status">
              <strong>Artifact Integrity:</strong>{" "}
              {integrity.verified ? "VERIFIED (SHA-256 match)" : "FAILED"} — {integrity.message}
            </div>
          )}

          {selectedVersion && modelCard && (
            <div style={{ marginTop: "1rem" }}>
              <div className="lifecycle-form-row">
                <h3 style={{ margin: 0, flex: 1 }}>
                  Model Card — {selectedModel.name} v{selectedVersion.version_number}
                </h3>
                <a
                  href={buildModelCardMarkdownUrl(selectedVersion.id)}
                  className="btn btn-secondary btn-sm"
                  download
                >
                  Download Markdown Card
                </a>
                {selectedVersion.experiment_id && (
                  <a
                    href={`#/experiments/${encodeURIComponent(selectedVersion.experiment_id)}/hub`}
                    className="btn btn-secondary btn-sm"
                  >
                    Open Experiment Hub
                  </a>
                )}
              </div>

              <div className="lifecycle-split-2">
                <div>
                  <h4>Auto-Generated Provenance Facts</h4>
                  <pre className="lifecycle-pre">
                    {JSON.stringify(modelCard.auto_generated_facts, null, 2)}
                  </pre>
                </div>
                <div>
                  <h4>User-Provided Descriptions</h4>
                  <form onSubmit={handleSaveNotes}>
                    <div className="lifecycle-form-field">
                      <label htmlFor="mc-intended">Intended Use</label>
                      <textarea
                        id="mc-intended"
                        rows={3}
                        value={intendedUse}
                        onChange={(e) => setIntendedUse(e.target.value)}
                        placeholder="Describe appropriate local evaluation contexts..."
                      />
                    </div>
                    <div className="lifecycle-form-field" style={{ marginTop: "0.5rem" }}>
                      <label htmlFor="mc-limits">Known Limitations & Risks</label>
                      <textarea
                        id="mc-limits"
                        rows={3}
                        value={userLimitations}
                        onChange={(e) => setUserLimitations(e.target.value)}
                        placeholder="Document subgroup gaps, drift assumptions, or data constraints..."
                      />
                    </div>
                    <button
                      type="submit"
                      className="btn btn-primary btn-sm"
                      style={{ marginTop: "0.5rem" }}
                    >
                      Save User Descriptions
                    </button>
                  </form>
                  {(modelCard.disclaimers?.suitability || modelCard.suitability_disclaimer) && (
                    <p className="muted" style={{ marginTop: "0.75rem", fontSize: "0.82rem" }}>
                      {modelCard.disclaimers?.suitability || modelCard.suitability_disclaimer}
                    </p>
                  )}
                </div>
              </div>

              <div style={{ marginTop: "1rem" }}>
                {renderLineagePanel ? (
                  renderLineagePanel(selectedVersion)
                ) : (
                  <LineageGraphPanel mode="model_version" entityId={selectedVersion.id} />
                )}
              </div>
            </div>
          )}
          {exportVersion && (
            <ModelExportPanel
              modelVersionId={exportVersion.id}
              versionLabel={`${selectedModel.name} v${exportVersion.version_number}`}
            />
          )}
        </section>
      )}
    </main>
  );
}

export default ModelRegistryPage;
