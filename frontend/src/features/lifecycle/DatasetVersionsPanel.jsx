import { useCallback, useEffect, useState } from "react";

import {
  compareDatasetVersions,
  deleteDatasetVersion,
  inspectDatasetVersionDependencies,
  listDatasetVersions,
  restoreDatasetVersion,
  uploadDatasetVersion,
} from "../../services/lifecycleApi.js";
import "./lifecycle.css";

const DEFAULT_API = {
  listDatasetVersions,
  uploadDatasetVersion,
  compareDatasetVersions,
  restoreDatasetVersion,
  inspectDatasetVersionDependencies,
  deleteDatasetVersion,
};

function DatasetVersionsPanel({ datasetId, api = DEFAULT_API, onVersionRestored }) {
  const [versions, setVersions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [file, setFile] = useState(null);
  const [description, setDescription] = useState("");
  const [activate, setActivate] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [baseId, setBaseId] = useState("");
  const [targetId, setTargetId] = useState("");
  const [comparison, setComparison] = useState(null);
  const [depsInfo, setDepsInfo] = useState(null);

  const loadVersions = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const res = await api.listDatasetVersions(datasetId, { signal });
        if (signal?.aborted) return;
        const list = res?.versions || [];
        setVersions(list);
        if (list.length >= 2 && !baseId && !targetId) {
          setBaseId(list[list.length - 1].id);
          setTargetId(list[0].id);
        }
      } catch (err) {
        if (err?.name === "AbortError") return;
        setError(err?.message || "Failed to load dataset versions.");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, baseId, datasetId, targetId]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadVersions(controller.signal);
    return () => controller.abort();
  }, [loadVersions]);

  async function handleUpload(e) {
    e.preventDefault();
    if (!file) {
      setError("Please select a CSV or XLSX file for the new dataset version.");
      return;
    }
    setUploading(true);
    setError("");
    setNotice("");
    try {
      const created = await api.uploadDatasetVersion(datasetId, {
        file,
        description: description.trim(),
        activate,
      });
      setFile(null);
      setDescription("");
      setNotice(`Uploaded immutable dataset version v${created.version_number}.`);
      await loadVersions();
      if (activate && onVersionRestored) onVersionRestored();
    } catch (err) {
      setError(err?.message || "Failed to upload dataset version.");
    } finally {
      setUploading(false);
    }
  }

  async function handleCompare() {
    if (!baseId || !targetId) return;
    setError("");
    try {
      const res = await api.compareDatasetVersions(datasetId, baseId, targetId);
      setComparison(res);
    } catch (err) {
      setError(err?.message || "Failed to compare dataset versions.");
    }
  }

  async function handleRestore(versionId) {
    setError("");
    setNotice("");
    try {
      const res = await api.restoreDatasetVersion(datasetId, versionId);
      setNotice(`Restored active dataset pointer to v${res.version_number}.`);
      await loadVersions();
      if (onVersionRestored) onVersionRestored();
    } catch (err) {
      setError(err?.message || "Failed to restore dataset version.");
    }
  }

  async function handleInspectDeps(versionId) {
    setError("");
    try {
      const res = await api.inspectDatasetVersionDependencies(datasetId, versionId);
      setDepsInfo(res);
    } catch (err) {
      setError(err?.message || "Failed to inspect version dependencies.");
    }
  }

  async function handleDelete(versionId, force = false) {
    setError("");
    setNotice("");
    try {
      const res = await api.deleteDatasetVersion(datasetId, versionId, { force });
      setNotice(
        `Version v${res.version_number} marked '${res.status}'. ${res.note || ""}`
      );
      setDepsInfo(null);
      await loadVersions();
    } catch (err) {
      setError(err?.message || "Could not delete dataset version.");
    }
  }

  return (
    <div>
      <h2>Immutable Dataset Versions</h2>
      <p className="muted">
        Uploaded versions remain immutable with SHA-256 checksums so past experiments stay
        traceable and never silently drift.
      </p>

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

      <form className="lifecycle-form-row" onSubmit={handleUpload}>
        <div className="lifecycle-form-field">
          <label htmlFor="dv-upload-file">New Version File (CSV / XLSX)</label>
          <input
            id="dv-upload-file"
            type="file"
            accept=".csv,.xlsx"
            onChange={(e) => setFile(e.target.files?.[0] || null)}
          />
        </div>
        <div className="lifecycle-form-field">
          <label htmlFor="dv-upload-desc">Version Description</label>
          <input
            id="dv-upload-desc"
            type="text"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="e.g. Q2 refresh with cleaned nulls"
            maxLength={500}
          />
        </div>
        <label style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
          <input
            type="checkbox"
            checked={activate}
            onChange={(e) => setActivate(e.target.checked)}
          />
          Set active
        </label>
        <button type="submit" className="btn btn-primary btn-sm" disabled={uploading}>
          {uploading ? "Uploading..." : "Upload New Version"}
        </button>
      </form>

      {loading && <p className="muted">Loading dataset versions...</p>}

      {!loading && versions.length > 0 && (
        <>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Version</th>
                  <th scope="col">Name</th>
                  <th scope="col">Shape</th>
                  <th scope="col">SHA-256</th>
                  <th scope="col">Status</th>
                  <th scope="col">Description</th>
                  <th scope="col">Actions</th>
                </tr>
              </thead>
              <tbody>
                {versions.map((v) => (
                  <tr key={v.id}>
                    <td>
                      <strong>v{v.version_number}</strong>
                    </td>
                    <td>{v.display_name}</td>
                    <td>
                      {v.row_count ?? "—"} × {v.column_count ?? "—"}
                    </td>
                    <td>
                      <code>{v.sha256_checksum?.slice(0, 12)}</code>
                    </td>
                    <td>
                      <span
                        className={`lifecycle-pill ${
                          v.status === "active"
                            ? "lifecycle-pill-validated"
                            : "lifecycle-pill-missing"
                        }`}
                      >
                        {v.status}
                      </span>
                    </td>
                    <td>{v.description || "—"}</td>
                    <td>
                      <div className="prep-step-actions">
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          disabled={v.status !== "active"}
                          onClick={() => handleRestore(v.id)}
                        >
                          Restore Active
                        </button>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => handleInspectDeps(v.id)}
                        >
                          Dependencies
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {depsInfo && (
            <div className="lifecycle-notice" role="region" aria-label="Version dependencies">
              <strong>
                Dependency Check —{" "}
                {depsInfo.can_safely_delete ? "Safe to delete" : "Deletion blocked by active references"}
              </strong>
              <ul>
                <li>Active jobs: {depsInfo.active_jobs?.length || 0}</li>
                <li>Active registered models: {depsInfo.active_model_versions?.length || 0}</li>
                <li>Experiments: {depsInfo.experiments?.length || 0}</li>
                <li>Immutable evaluations: {depsInfo.immutable_evaluations?.length || 0}</li>
              </ul>
              {depsInfo.blocking_reasons?.length > 0 && (
                <p>{depsInfo.blocking_reasons.join(" ")}</p>
              )}
              <div className="prep-step-actions">
                <button
                  type="button"
                  className="btn btn-danger btn-sm"
                  disabled={!depsInfo.can_safely_delete}
                  onClick={() => handleDelete(depsInfo.entity_id, false)}
                >
                  Delete Version File
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => setDepsInfo(null)}
                >
                  Dismiss
                </button>
              </div>
            </div>
          )}

          {versions.length >= 2 && (
            <div style={{ marginTop: "1.25rem" }}>
              <h3>Compare Dataset Versions</h3>
              <div className="lifecycle-form-row">
                <div className="lifecycle-form-field">
                  <label htmlFor="dv-cmp-base">Base Version</label>
                  <select
                    id="dv-cmp-base"
                    value={baseId}
                    onChange={(e) => setBaseId(e.target.value)}
                  >
                    {versions.map((v) => (
                      <option key={v.id} value={v.id}>
                        v{v.version_number} — {v.display_name}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="lifecycle-form-field">
                  <label htmlFor="dv-cmp-target">Target Version</label>
                  <select
                    id="dv-cmp-target"
                    value={targetId}
                    onChange={(e) => setTargetId(e.target.value)}
                  >
                    {versions.map((v) => (
                      <option key={v.id} value={v.id}>
                        v{v.version_number} — {v.display_name}
                      </option>
                    ))}
                  </select>
                </div>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={handleCompare}
                >
                  Compare Versions
                </button>
              </div>

              {comparison && (
                <div className="lifecycle-notice">
                  <div>
                    <strong>Compatibility:</strong>{" "}
                    <span className="format-pill">{comparison.compatibility}</span> · Row delta:{" "}
                    <strong>
                      {comparison.deltas?.row_count_delta ?? comparison.row_count_delta ?? 0}
                    </strong>{" "}
                    · Column delta:{" "}
                    <strong>
                      {comparison.deltas?.column_count_delta ?? comparison.column_count_delta ?? 0}
                    </strong>
                  </div>
                  <p style={{ margin: "0.4rem 0 0" }}>
                    Added columns:{" "}
                    {(comparison.schema_changes?.added_columns || comparison.added_columns || []).join(
                      ", "
                    ) || "None"}{" "}
                    · Removed columns:{" "}
                    {(
                      comparison.schema_changes?.removed_columns ||
                      comparison.removed_columns ||
                      []
                    ).join(", ") || "None"}
                  </p>
                  {(comparison.methodology_disclosure || comparison.row_diff_limitation) && (
                    <p className="muted" style={{ margin: "0.4rem 0 0" }}>
                      {comparison.methodology_disclosure || comparison.row_diff_limitation}
                    </p>
                  )}
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}

export default DatasetVersionsPanel;
