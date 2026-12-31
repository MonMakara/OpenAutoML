import { useCallback, useEffect, useState } from "react";

import {
  addEntityTag,
  archiveExperiment,
  bindExperimentDatasetVersion,
  compareConfigVersions,
  createEntityNote,
  deleteEntityNote,
  getExperimentOverview,
  getExperimentTimeline,
  listDatasetVersions,
  listEntityNotes,
  listEntityTags,
  listExperimentConfigVersions,
  removeEntityTag,
  restoreExperiment,
  updateExperimentMetadata,
} from "../../services/lifecycleApi.js";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import LineageGraphPanel from "./LineageGraphPanel.jsx";
import PortabilityPanel from "./PortabilityPanel.jsx";
import "./lifecycle.css";

const DEFAULT_API = {
  getExperimentOverview,
  getExperimentTimeline,
  listExperimentConfigVersions,
  compareConfigVersions,
  listDatasetVersions,
  bindExperimentDatasetVersion,
  archiveExperiment,
  restoreExperiment,
  updateExperimentMetadata,
  listEntityTags,
  addEntityTag,
  removeEntityTag,
  listEntityNotes,
  createEntityNote,
  deleteEntityNote,
};

const TABS = [
  { id: "overview", label: "Overview" },
  { id: "timeline", label: "Activity Timeline" },
  { id: "versions", label: "Config Versions" },
  { id: "lineage", label: "Lineage Graph" },
  { id: "notes", label: "Tags & Notes" },
  { id: "portability", label: "Export & Import" },
];

const NOTE_CATEGORIES = [
  "general",
  "rationale",
  "preprocessing",
  "model_config",
  "observation",
  "limitation",
];

function ExperimentLifecyclePage({
  experimentId,
  api = DEFAULT_API,
  extraTabs = [],
}) {
  const [activeTab, setActiveTab] = useState("overview");
  const [overview, setOverview] = useState(null);
  const [timeline, setTimeline] = useState([]);
  const [actorFilter, setActorFilter] = useState("");
  const [versions, setVersions] = useState([]);
  const [baseVerId, setBaseVerId] = useState("");
  const [targetVerId, setTargetVerId] = useState("");
  const [diffResult, setDiffResult] = useState(null);
  const [datasetVersions, setDatasetVersions] = useState([]);
  const [tags, setTags] = useState([]);
  const [newTag, setNewTag] = useState("");
  const [notes, setNotes] = useState([]);
  const [noteTitle, setNoteTitle] = useState("");
  const [noteContent, setNoteContent] = useState("");
  const [noteCategory, setNoteCategory] = useState("observation");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [statusMessage, setStatusMessage] = useState("");

  const loadWorkspace = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const [ov, tl, vers, tagRes, noteRes] = await Promise.all([
          api.getExperimentOverview(experimentId, { signal }),
          api.getExperimentTimeline(experimentId, { actor_type: actorFilter || undefined }, { signal }),
          api.listExperimentConfigVersions(experimentId, { signal }),
          api.listEntityTags("experiment", experimentId, { signal }),
          api.listEntityNotes("experiment", experimentId, { signal }),
        ]);
        if (signal?.aborted) return;
        setOverview(ov);
        setTimeline(tl?.items || []);
        const verList = vers?.versions || [];
        setVersions(verList);
        if (verList.length >= 2 && !baseVerId && !targetVerId) {
          setBaseVerId(verList[verList.length - 1].id);
          setTargetVerId(verList[0].id);
        }
        setTags(tagRes?.tags || []);
        setNotes(noteRes?.notes || []);
        if (ov?.dataset_id) {
          const dvRes = await api.listDatasetVersions(ov.dataset_id, { signal });
          if (!signal?.aborted) {
            setDatasetVersions(dvRes?.versions || []);
          }
        }
      } catch (err) {
        if (err?.name === "AbortError") return;
        setError(err?.message || "Failed to load experiment lifecycle hub.");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [actorFilter, api, baseVerId, experimentId, targetVerId]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadWorkspace(controller.signal);
    return () => controller.abort();
  }, [loadWorkspace]);

  async function handleTogglePin() {
    if (!overview) return;
    setError("");
    try {
      const updated = await api.updateExperimentMetadata(experimentId, {
        is_pinned: !overview.is_pinned,
      });
      setOverview(updated);
      setStatusMessage(updated.is_pinned ? "Experiment pinned." : "Experiment unpinned.");
    } catch (err) {
      setError(err?.message || "Failed to update pin status.");
    }
  }

  async function handleArchiveToggle() {
    if (!overview) return;
    setError("");
    try {
      const updated = overview.is_archived
        ? await api.restoreExperiment(experimentId)
        : await api.archiveExperiment(experimentId, "Archived from Lifecycle Hub");
      setOverview(updated);
      setStatusMessage(updated.is_archived ? "Experiment archived." : "Experiment restored.");
    } catch (err) {
      setError(err?.message || "Failed to update archive state.");
    }
  }

  async function handleDatasetVersionChange(versionId) {
    if (!versionId) return;
    setError("");
    try {
      await api.bindExperimentDatasetVersion(experimentId, versionId);
      setStatusMessage("Bound experiment to selected dataset version.");
      await loadWorkspace();
    } catch (err) {
      setError(err?.message || "Failed to bind dataset version.");
    }
  }

  async function handleCompareVersions() {
    if (!baseVerId || !targetVerId) return;
    setError("");
    try {
      const diff = await api.compareConfigVersions(baseVerId, targetVerId);
      setDiffResult(diff);
    } catch (err) {
      setError(err?.message || "Failed to compare configuration versions.");
    }
  }

  async function handleAddTag(e) {
    e.preventDefault();
    if (!newTag.trim()) return;
    setError("");
    try {
      const res = await api.addEntityTag("experiment", experimentId, newTag.trim());
      setTags(res?.tags || []);
      setNewTag("");
    } catch (err) {
      setError(err?.message || "Failed to add tag.");
    }
  }

  async function handleRemoveTag(tag) {
    setError("");
    try {
      const res = await api.removeEntityTag("experiment", experimentId, tag);
      setTags(res?.tags || []);
    } catch (err) {
      setError(err?.message || "Failed to remove tag.");
    }
  }

  async function handleCreateNote(e) {
    e.preventDefault();
    if (!noteContent.trim()) return;
    setError("");
    try {
      const created = await api.createEntityNote("experiment", experimentId, {
        title: noteTitle.trim(),
        content: noteContent.trim(),
        category: noteCategory,
      });
      setNotes((prev) => [created, ...prev]);
      setNoteTitle("");
      setNoteContent("");
    } catch (err) {
      setError(err?.message || "Failed to save note.");
    }
  }

  async function handleDeleteNote(noteId) {
    setError("");
    try {
      await api.deleteEntityNote(noteId);
      setNotes((prev) => prev.filter((n) => n.id !== noteId));
    } catch (err) {
      setError(err?.message || "Failed to delete note.");
    }
  }

  const allTabs = [...TABS, ...extraTabs];
  const counts = overview?.counts || {};

  return (
    <main>
      <nav className="detail-nav" aria-label="Experiment hub navigation">
        <a href="#/experiments" className="btn btn-secondary btn-sm">
          ← All Experiments
        </a>
        <a href="#/models" className="btn btn-secondary btn-sm">
          Model Registry
        </a>
        <a href="#/reproducibility" className="btn btn-secondary btn-sm">
          Reproducibility
        </a>
        <a href="#/jobs" className="btn btn-secondary btn-sm">
          Job Center
        </a>
      </nav>

      <header className="detail-header">
        <div>
          <h1 className="detail-title">
            {overview?.name || "Experiment Lifecycle Hub"}{" "}
            {overview?.is_pinned && (
              <span className="lifecycle-pill lifecycle-pill-preferred">Pinned</span>
            )}
            {overview?.is_archived && (
              <span className="lifecycle-pill lifecycle-pill-archived">Archived</span>
            )}
          </h1>
          <p className="app-subtitle">
            {overview
              ? `Target: ${overview.target_column} · Problem: ${overview.problem_type.replaceAll("_", " ")} · Status: ${overview.status}`
              : "Unified lifecycle tracking, configuration diffs, lineage, and provenance."}
          </p>
        </div>
        <div className="detail-actions">
          <a
            href={`#/experiments/${encodeURIComponent(experimentId)}`}
            className="btn btn-secondary btn-sm"
          >
            Edit Wizard
          </a>
          <a
            href={`#/training/new?experimentId=${encodeURIComponent(experimentId)}`}
            className="btn btn-primary btn-sm"
          >
            Train Models
          </a>
          <a
            href={`#/optimization/new?experimentId=${encodeURIComponent(experimentId)}`}
            className="btn btn-secondary btn-sm"
          >
            Optimize
          </a>
          <button type="button" className="btn btn-secondary btn-sm" onClick={handleTogglePin}>
            {overview?.is_pinned ? "Unpin" : "Pin"}
          </button>
          <button type="button" className="btn btn-secondary btn-sm" onClick={handleArchiveToggle}>
            {overview?.is_archived ? "Restore" : "Archive"}
          </button>
        </div>
      </header>

      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}
      {statusMessage && (
        <div className="lifecycle-notice" role="status">
          {statusMessage}
        </div>
      )}

      {loading && (
        <section className="card" role="status">
          <p className="muted">Loading experiment lifecycle workspace...</p>
        </section>
      )}

      {!loading && overview && (
        <>
          <div className="eda-tabs" role="tablist" aria-label="Experiment lifecycle sections">
            {allTabs.map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={activeTab === tab.id}
                className={`eda-tab ${activeTab === tab.id ? "active" : ""}`}
                onClick={() => setActiveTab(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {activeTab === "overview" && (
            <section className="card">
              <h2>Lifecycle Summary</h2>
              <div className="lifecycle-grid">
                <div className="lifecycle-kpi">
                  <div className="lifecycle-kpi-label">Training Runs</div>
                  <div className="lifecycle-kpi-value">{counts.training_runs ?? 0}</div>
                </div>
                <div className="lifecycle-kpi">
                  <div className="lifecycle-kpi-label">Optimization Runs</div>
                  <div className="lifecycle-kpi-value">{counts.optimization_runs ?? 0}</div>
                </div>
                <div className="lifecycle-kpi">
                  <div className="lifecycle-kpi-label">Evaluations</div>
                  <div className="lifecycle-kpi-value">{counts.evaluations ?? 0}</div>
                </div>
                <div className="lifecycle-kpi">
                  <div className="lifecycle-kpi-label">Explainability Runs</div>
                  <div className="lifecycle-kpi-value">{counts.explainability_runs ?? 0}</div>
                </div>
                <div className="lifecycle-kpi">
                  <div className="lifecycle-kpi-label">Registered Models</div>
                  <div className="lifecycle-kpi-value">{counts.registered_model_versions ?? 0}</div>
                </div>
                <div className="lifecycle-kpi">
                  <div className="lifecycle-kpi-label">Reproductions</div>
                  <div className="lifecycle-kpi-value">{counts.reproduction_runs ?? 0}</div>
                </div>
              </div>

              <div className="lifecycle-form-row">
                <div className="lifecycle-form-field">
                  <label htmlFor="exp-dataset-version-select">Bound Dataset Version</label>
                  <select
                    id="exp-dataset-version-select"
                    value={overview.dataset_version_id || ""}
                    onChange={(e) => handleDatasetVersionChange(e.target.value)}
                  >
                    <option value="">Default active dataset version</option>
                    {datasetVersions.map((dv) => (
                      <option key={dv.id} value={dv.id}>
                        v{dv.version_number} — {dv.display_name} ({dv.row_count} rows, {dv.status})
                      </option>
                    ))}
                  </select>
                </div>
                <a
                  href={`#/datasets/${encodeURIComponent(overview.dataset_id)}`}
                  className="btn btn-secondary btn-sm"
                >
                  Inspect Dataset Versions
                </a>
              </div>
            </section>
          )}

          {activeTab === "timeline" && (
            <section className="card">
              <div className="lifecycle-form-row">
                <h2 style={{ margin: 0, flex: 1 }}>Unified Activity Timeline</h2>
                <div className="lifecycle-form-field" style={{ maxWidth: 220 }}>
                  <label htmlFor="timeline-actor-filter">Actor Filter</label>
                  <select
                    id="timeline-actor-filter"
                    value={actorFilter}
                    onChange={(e) => setActorFilter(e.target.value)}
                  >
                    <option value="">All Actors</option>
                    <option value="user">User Actions</option>
                    <option value="system">System / ML Runs</option>
                  </select>
                </div>
              </div>
              {timeline.length === 0 ? (
                <p className="muted">No timeline events recorded yet.</p>
              ) : (
                <ul className="lifecycle-timeline">
                  {timeline.map((ev, idx) => (
                    <li
                      key={`${ev.timestamp}-${ev.event_type}-${idx}`}
                      className={`lifecycle-timeline-item actor-${ev.actor_type || "system"}`}
                    >
                      <div>
                        <strong>{ev.summary}</strong>{" "}
                        <span className="format-pill">{ev.event_type}</span>{" "}
                        <span className="muted">({ev.actor_type})</span>
                      </div>
                      <div className="muted" style={{ fontSize: "0.8rem" }}>
                        {ev.timestamp ? new Date(ev.timestamp).toLocaleString() : "—"}
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          )}

          {activeTab === "versions" && (
            <section className="card">
              <h2>Configuration Version History & Diff</h2>
              {versions.length === 0 ? (
                <p className="muted">No configuration versions saved yet.</p>
              ) : (
                <>
                  <div className="lifecycle-form-row">
                    <div className="lifecycle-form-field">
                      <label htmlFor="cfg-ver-base">Base Version</label>
                      <select
                        id="cfg-ver-base"
                        value={baseVerId}
                        onChange={(e) => setBaseVerId(e.target.value)}
                      >
                        <option value="">Select base version</option>
                        {versions.map((v) => (
                          <option key={v.id} value={v.id}>
                            {v.config_type} v{v.version_number} ({v.config_checksum?.slice(0, 8)})
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="lifecycle-form-field">
                      <label htmlFor="cfg-ver-target">Target Version</label>
                      <select
                        id="cfg-ver-target"
                        value={targetVerId}
                        onChange={(e) => setTargetVerId(e.target.value)}
                      >
                        <option value="">Select target version</option>
                        {versions.map((v) => (
                          <option key={v.id} value={v.id}>
                            {v.config_type} v{v.version_number} ({v.config_checksum?.slice(0, 8)})
                          </option>
                        ))}
                      </select>
                    </div>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={handleCompareVersions}
                      disabled={!baseVerId || !targetVerId}
                    >
                      Compare Versions
                    </button>
                  </div>

                  {diffResult && (
                    <div className="lifecycle-notice">
                      <strong>
                        {diffResult.total_changes} change(s) detected
                      </strong>
                      {diffResult.changes?.length > 0 && (
                        <ul>
                          {diffResult.changes.map((c, idx) => (
                            <li key={`${c.path}-${idx}`}>
                              <code>{c.path}</code> ({c.category}):{" "}
                              <code>{JSON.stringify(c.before)}</code> →{" "}
                              <code>{JSON.stringify(c.after)}</code>
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  )}

                  <div className="table-scroll">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th scope="col">Type</th>
                          <th scope="col">Version</th>
                          <th scope="col">Checksum</th>
                          <th scope="col">Description</th>
                          <th scope="col">Created</th>
                        </tr>
                      </thead>
                      <tbody>
                        {versions.map((v) => (
                          <tr key={v.id}>
                            <td>{v.config_type}</td>
                            <td>v{v.version_number}</td>
                            <td>
                              <code>{v.config_checksum?.slice(0, 12)}</code>
                            </td>
                            <td>{v.description || "—"}</td>
                            <td>{new Date(v.created_at).toLocaleString()}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </section>
          )}

          {activeTab === "lineage" && (
            <section className="card">
              <LineageGraphPanel mode="experiment" entityId={experimentId} />
            </section>
          )}

          {activeTab === "notes" && (
            <section className="card">
              <h2>Tags & Sanitized Notes</h2>
              <form className="lifecycle-form-row" onSubmit={handleAddTag}>
                <div className="lifecycle-form-field">
                  <label htmlFor="exp-new-tag">Add Tag</label>
                  <input
                    id="exp-new-tag"
                    type="text"
                    value={newTag}
                    onChange={(e) => setNewTag(e.target.value)}
                    placeholder="e.g. baseline, churn-v2"
                    maxLength={64}
                  />
                </div>
                <button type="submit" className="btn btn-primary btn-sm">
                  Add Tag
                </button>
              </form>

              <div className="lifecycle-tags-row" aria-label="Experiment tags">
                {tags.length === 0 && <span className="muted">No tags assigned.</span>}
                {tags.map((tag) => (
                  <span key={tag} className="lifecycle-tag">
                    {tag}
                    <button
                      type="button"
                      aria-label={`Remove tag ${tag}`}
                      onClick={() => handleRemoveTag(tag)}
                    >
                      ×
                    </button>
                  </span>
                ))}
              </div>

              <hr />
              <form onSubmit={handleCreateNote}>
                <div className="lifecycle-form-row">
                  <div className="lifecycle-form-field">
                    <label htmlFor="exp-note-title">Note Title</label>
                    <input
                      id="exp-note-title"
                      type="text"
                      value={noteTitle}
                      onChange={(e) => setNoteTitle(e.target.value)}
                      placeholder="Short observation title"
                      maxLength={140}
                    />
                  </div>
                  <div className="lifecycle-form-field" style={{ maxWidth: 200 }}>
                    <label htmlFor="exp-note-cat">Category</label>
                    <select
                      id="exp-note-cat"
                      value={noteCategory}
                      onChange={(e) => setNoteCategory(e.target.value)}
                    >
                      {NOTE_CATEGORIES.map((cat) => (
                        <option key={cat} value={cat}>
                          {cat.replaceAll("_", " ")}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
                <div className="lifecycle-form-field">
                  <label htmlFor="exp-note-content">Note Content (plain text / Markdown)</label>
                  <textarea
                    id="exp-note-content"
                    rows={3}
                    value={noteContent}
                    onChange={(e) => setNoteContent(e.target.value)}
                    placeholder="Record modeling assumptions, feature observations, or known limitations..."
                  />
                </div>
                <div style={{ marginTop: "0.5rem" }}>
                  <button type="submit" className="btn btn-primary btn-sm">
                    Save Note
                  </button>
                </div>
              </form>

              <div style={{ marginTop: "1rem" }}>
                {notes.map((n) => (
                  <article key={n.id} className="lifecycle-note-card">
                    <div className="lifecycle-form-row" style={{ marginBottom: "0.3rem" }}>
                      <strong>{n.title || "Untitled Note"}</strong>
                      <span className="format-pill">{n.category}</span>
                      <span className="muted" style={{ flex: 1, fontSize: "0.8rem" }}>
                        {new Date(n.created_at).toLocaleString()}
                      </span>
                      <button
                        type="button"
                        className="btn btn-danger btn-sm"
                        onClick={() => handleDeleteNote(n.id)}
                      >
                        Delete
                      </button>
                    </div>
                    <p style={{ margin: 0, whiteSpace: "pre-wrap" }}>{n.content}</p>
                  </article>
                ))}
              </div>
            </section>
          )}

          {activeTab === "portability" && (
            <section className="card">
              <PortabilityPanel experimentId={experimentId} datasetId={overview.dataset_id} />
            </section>
          )}

          {extraTabs.map(
            (tab) =>
              activeTab === tab.id && (
                <section key={tab.id} className="card">
                  {tab.render(overview)}
                </section>
              )
          )}
        </>
      )}
    </main>
  );
}

export default ExperimentLifecyclePage;
