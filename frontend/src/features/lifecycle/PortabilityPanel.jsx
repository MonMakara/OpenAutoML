import { useState } from "react";

import {
  buildExperimentExportUrl,
  importExperimentConfig,
} from "../../services/lifecycleApi.js";
import "./lifecycle.css";

const DEFAULT_API = {
  importExperimentConfig,
};

function PortabilityPanel({ experimentId, datasetId, api = DEFAULT_API }) {
  const [payloadJson, setPayloadJson] = useState("");
  const [filename, setFilename] = useState("experiment-config.json");
  const [nameOverride, setNameOverride] = useState("");
  const [preview, setPreview] = useState(null);
  const [confirmedReview, setConfirmedReview] = useState(false);
  const [createdExp, setCreatedExp] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  async function handleFileSelect(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    const lower = file.name.toLowerCase();
    if (lower.endsWith(".pkl") || lower.endsWith(".pickle") || lower.endsWith(".joblib")) {
      setError(
        "Binary model or pickle files (.pkl/.joblib) are blocked. Only declarative JSON configs/manifests may be imported."
      );
      return;
    }
    setError("");
    setFilename(file.name);
    const text = await file.text();
    setPayloadJson(text);
    setPreview(null);
    setConfirmedReview(false);
    setCreatedExp(null);
  }

  async function handlePreview(e) {
    e.preventDefault();
    if (!payloadJson.trim()) {
      setError("Paste or upload a declarative JSON configuration/manifest first.");
      return;
    }
    setSubmitting(true);
    setError("");
    setCreatedExp(null);
    try {
      const res = await api.importExperimentConfig({
        payload_json: payloadJson,
        target_dataset_id: datasetId || null,
        confirmed_review: false,
        filename,
      });
      setPreview(res);
      setConfirmedReview(false);
    } catch (err) {
      setError(err?.message || "Import validation failed.");
      setPreview(null);
    } finally {
      setSubmitting(false);
    }
  }

  async function handleCreateFromImport() {
    if (!confirmedReview || !datasetId) return;
    setSubmitting(true);
    setError("");
    try {
      const res = await api.importExperimentConfig({
        payload_json: payloadJson,
        target_dataset_id: datasetId,
        confirmed_review: true,
        name_override: nameOverride.trim() || null,
        filename,
      });
      setCreatedExp(res);
    } catch (err) {
      setError(err?.message || "Failed to create draft experiment from import.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div>
      <h2>Safe Experiment Export & Validated Import</h2>
      <p className="muted">
        Exports are strictly declarative and exclude raw dataset rows, secrets, local filesystem
        paths, and binary model weights. Imported JSON files are validated as untrusted input and
        always require explicit review before creating a fresh local draft experiment.
      </p>

      {experimentId && (
        <div style={{ marginBottom: "1.25rem" }}>
          <h3>Export Current Experiment</h3>
          <div className="prep-step-actions">
            <a
              href={buildExperimentExportUrl(experimentId, { format: "json_config" })}
              className="btn btn-primary btn-sm"
              download
            >
              Export JSON Config
            </a>
            <a
              href={buildExperimentExportUrl(experimentId, { format: "reproduction_manifest" })}
              className="btn btn-secondary btn-sm"
              download
            >
              Export Reproduction Manifest
            </a>
            <a
              href={buildExperimentExportUrl(experimentId, { format: "csv_metrics" })}
              className="btn btn-secondary btn-sm"
              download
            >
              Export CSV Metrics
            </a>
            <a
              href={buildExperimentExportUrl(experimentId, { format: "markdown" })}
              className="btn btn-secondary btn-sm"
              download
            >
              Export Markdown Summary
            </a>
          </div>
        </div>
      )}

      <hr />
      <h3>Import Declarative JSON Configuration / Manifest</h3>

      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}

      <form onSubmit={handlePreview}>
        <div className="lifecycle-form-row">
          <div className="lifecycle-form-field">
            <label htmlFor="port-file">Load Local JSON File (optional)</label>
            <input
              id="port-file"
              type="file"
              accept=".json,application/json"
              onChange={handleFileSelect}
            />
          </div>
          <div className="lifecycle-form-field">
            <label htmlFor="port-name">Draft Name Override (optional)</label>
            <input
              id="port-name"
              type="text"
              value={nameOverride}
              onChange={(e) => setNameOverride(e.target.value)}
              placeholder="e.g. Imported Baseline"
              maxLength={120}
            />
          </div>
        </div>

        <div className="lifecycle-form-field">
          <label htmlFor="port-json">Declarative JSON Payload</label>
          <textarea
            id="port-json"
            rows={6}
            value={payloadJson}
            onChange={(e) => {
              setPayloadJson(e.target.value);
              setPreview(null);
              setConfirmedReview(false);
            }}
            placeholder='{"export_type": "experiment_config", ...}'
          />
        </div>

        <div style={{ marginTop: "0.6rem" }}>
          <button type="submit" className="btn btn-secondary btn-sm" disabled={submitting}>
            {submitting ? "Validating..." : "Validate & Preview Import"}
          </button>
        </div>
      </form>

      {preview && (
        <div className="lifecycle-notice" style={{ marginTop: "1rem" }}>
          <div>
            <strong>Validation Status:</strong>{" "}
            {preview.valid ? "VALID (Ready for Review)" : "INVALID"} · Kind:{" "}
            <code>{preview.import_kind}</code>
          </div>
          {(preview.errors || []).length > 0 && (
            <ul>
              {preview.errors.map((errMsg, idx) => (
                <li key={idx}>{errMsg}</li>
              ))}
            </ul>
          )}
          {(preview.warnings || []).length > 0 && (
            <ul>
              {preview.warnings.map((warn, idx) => (
                <li key={idx}>{warn}</li>
              ))}
            </ul>
          )}
          {preview.security_notice && (
            <p className="muted" style={{ fontSize: "0.84rem" }}>
              {preview.security_notice}
            </p>
          )}

          {preview.valid && (
            <div style={{ marginTop: "0.75rem" }}>
              <label style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
                <input
                  type="checkbox"
                  checked={confirmedReview}
                  onChange={(e) => setConfirmedReview(e.target.checked)}
                />
                I have reviewed this untrusted configuration and confirm creating a fresh local
                draft experiment.
              </label>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                style={{ marginTop: "0.5rem" }}
                disabled={!confirmedReview || !datasetId || submitting}
                onClick={handleCreateFromImport}
              >
                Create Local Draft Experiment
              </button>
            </div>
          )}
        </div>
      )}

      {createdExp && (
        <div className="lifecycle-notice" role="status" style={{ marginTop: "0.75rem" }}>
          Created fresh draft experiment <strong>{createdExp.name}</strong> (status:{" "}
          <code>{createdExp.status}</code>).{" "}
          <a
            href={`#/experiments/${encodeURIComponent(createdExp.experiment_id)}/hub`}
            className="btn btn-secondary btn-sm"
          >
            Open Imported Hub →
          </a>
        </div>
      )}
    </div>
  );
}

export default PortabilityPanel;
