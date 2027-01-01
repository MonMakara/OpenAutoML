import { useCallback, useEffect, useState } from "react";

import {
  buildModelExportDownloadUrl,
  createModelExport,
  getModelIntegrationExamples,
  listModelExportFormats,
  listModelExports,
} from "../../services/inferenceApi.js";
import "./inference.css";

const DEFAULT_API = {
  listModelExportFormats,
  getModelIntegrationExamples,
  createModelExport,
  listModelExports,
  buildModelExportDownloadUrl,
};

function ModelExportPanel({ modelVersionId, versionLabel = "", api = DEFAULT_API }) {
  const [capabilities, setCapabilities] = useState(null);
  const [examplesData, setExamplesData] = useState(null);
  const [exportsList, setExportsList] = useState([]);
  const [activeExampleKey, setActiveExampleKey] = useState("");
  const [background, setBackground] = useState(false);
  const [loading, setLoading] = useState(true);
  const [exportingFormat, setExportingFormat] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const loadWorkspace = useCallback(
    async (signal) => {
      if (!modelVersionId) return;
      setLoading(true);
      setError("");
      try {
        const [caps, ex, history] = await Promise.all([
          api.listModelExportFormats(modelVersionId, {}, { signal }),
          api.getModelIntegrationExamples(modelVersionId, {}, { signal }),
          api.listModelExports({ model_version_id: modelVersionId, limit: 20, offset: 0 }, { signal }),
        ]);
        if (signal?.aborted) return;
        setCapabilities(caps);
        setExamplesData(ex);
        const exKeys = Object.keys(ex?.examples || {});
        if (exKeys.length > 0) {
          setActiveExampleKey((prev) => (prev && ex?.examples?.[prev] ? prev : exKeys[0]));
        }
        setExportsList(history?.items || []);
      } catch (err) {
        if (err?.name !== "AbortError") {
          setError(err?.message || "Failed to load model export workspace.");
        }
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, modelVersionId]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadWorkspace(controller.signal);
    return () => controller.abort();
  }, [loadWorkspace]);

  async function handleExport(format) {
    if (!modelVersionId) return;
    setExportingFormat(format);
    setError("");
    setNotice("");
    try {
      const created = await api.createModelExport(modelVersionId, {
        export_format: format,
        background,
      });
      const parityStatus =
        created?.parity_verification?.status || created?.parity_status || "unknown";
      setNotice(
        created?.background_job_id
          ? `Export queued via Job Center (${created.background_job_id}).`
          : `Export '${created.export_format}' completed (parity: ${parityStatus}).`
      );
      const refreshed = await api.listModelExports({
        model_version_id: modelVersionId,
        limit: 20,
        offset: 0,
      });
      setExportsList(refreshed?.items || []);
    } catch (err) {
      setError(err?.message || `Failed to export model in format '${format}'.`);
    } finally {
      setExportingFormat("");
    }
  }

  if (!modelVersionId) return null;

  const formats = capabilities?.formats || [];
  const examples = examplesData?.examples || {};
  const exampleKeys = Object.keys(examples);

  return (
    <section className="card" style={{ marginTop: "1rem" }} aria-label="Model export workspace">
      <div className="lifecycle-form-row">
        <div style={{ flex: 1 }}>
          <h3 style={{ margin: 0 }}>
            Model Export & Integration Examples{versionLabel ? ` — ${versionLabel}` : ""}
          </h3>
          <p className="muted" style={{ margin: "0.25rem 0 0", fontSize: "0.85rem" }}>
            Export immutable model packages with SHA-256 verification and parity checks. Loading
            exported Python <code>.joblib</code> artifacts is safe only for trusted runs you
            control.
          </p>
        </div>
        <label style={{ display: "flex", alignItems: "center", gap: "0.4rem", fontSize: "0.85rem" }}>
          <input
            type="checkbox"
            checked={background}
            onChange={(e) => setBackground(e.target.checked)}
          />
          Run via M11 Background Job Manager
        </label>
      </div>

      {error && (
        <div className="alert alert-error" role="alert" style={{ marginTop: "0.75rem" }}>
          {error}
        </div>
      )}
      {notice && (
        <div className="lifecycle-notice" role="status" style={{ marginTop: "0.75rem" }}>
          {notice}
        </div>
      )}

      {loading ? (
        <p className="muted" style={{ marginTop: "0.75rem" }}>
          Loading export capabilities and integration examples...
        </p>
      ) : (
        <>
          <div style={{ marginTop: "0.85rem" }}>
            <h4>Supported Export Formats</h4>
            {formats.map((fmt) => (
              <div
                key={fmt.format}
                className={`inference-format-card ${fmt.available ? "" : "unavailable"}`}
              >
                <div className="lifecycle-form-row">
                  <div style={{ flex: 1 }}>
                    <strong>{fmt.label}</strong>{" "}
                    <span className="format-pill">{fmt.format}</span>{" "}
                    <span
                      className={`lifecycle-pill ${
                        fmt.available ? "lifecycle-pill-preferred" : "lifecycle-pill-archived"
                      }`}
                    >
                      {fmt.available ? "available" : "unavailable"}
                    </span>
                  </div>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={!fmt.available || Boolean(exportingFormat)}
                    onClick={() => handleExport(fmt.format)}
                  >
                    {exportingFormat === fmt.format ? "Exporting..." : `Export ${fmt.format}`}
                  </button>
                </div>

                {fmt.dependency_requirements?.length > 0 && (
                  <div className="muted" style={{ fontSize: "0.82rem", marginTop: "0.35rem" }}>
                    Dependencies: {fmt.dependency_requirements.join(", ")}
                  </div>
                )}

                {fmt.security_warning && (
                  <p className="muted" style={{ fontSize: "0.81rem", margin: "0.35rem 0 0" }}>
                    {fmt.security_warning}
                  </p>
                )}

                {fmt.unavailable_reasons?.length > 0 && (
                  <ul style={{ margin: "0.4rem 0 0", paddingLeft: "1.2rem", fontSize: "0.82rem" }}>
                    {fmt.unavailable_reasons.map((reason, idx) => (
                      <li key={idx}>{reason}</li>
                    ))}
                  </ul>
                )}
              </div>
            ))}
          </div>

          <div style={{ marginTop: "1rem" }}>
            <h4>Version Export Packages & Parity Verification</h4>
            {exportsList.length === 0 ? (
              <p className="muted" style={{ fontSize: "0.86rem" }}>
                No exports created for this version yet.
              </p>
            ) : (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Format</th>
                      <th>Status</th>
                      <th>Parity Check</th>
                      <th>Size / SHA-256</th>
                      <th>Download</th>
                    </tr>
                  </thead>
                  <tbody>
                    {exportsList.map((exp) => {
                      const parityObj = exp.parity_verification || exp.parity_summary || {};
                      const parityStatus = parityObj.status || exp.parity_status || "not_applicable";
                      const sizeBytes = exp.file_size_bytes ?? exp.package_size_bytes;
                      const sha = exp.sha256_checksum || exp.package_sha256;
                      return (
                        <tr key={exp.id}>
                          <td>
                            <code>{exp.export_format}</code>
                          </td>
                          <td>
                            <span className={`lifecycle-pill lifecycle-pill-${exp.status}`}>
                              {exp.status}
                            </span>
                          </td>
                          <td>
                            <code>{parityStatus}</code>
                            {parityObj.max_abs_diff !== undefined &&
                              parityObj.max_abs_diff !== null && (
                                <span className="muted" style={{ fontSize: "0.8rem" }}>
                                  {" "}
                                  (max diff: {Number(parityObj.max_abs_diff).toExponential(2)})
                                </span>
                              )}
                          </td>
                          <td>
                            {sizeBytes ? `${sizeBytes} B` : "—"}
                            {sha && (
                              <div className="muted" style={{ fontSize: "0.75rem" }}>
                                <code>{sha.slice(0, 12)}…</code>
                              </div>
                            )}
                          </td>
                          <td>
                            {exp.download_available ? (
                              <a
                                className="btn btn-secondary btn-sm"
                                href={api.buildModelExportDownloadUrl(exp.id)}
                              >
                                Download
                              </a>
                            ) : exp.background_job_id ? (
                              <a href={`#/jobs/${encodeURIComponent(exp.background_job_id)}`}>
                                Job {exp.background_job_id.slice(0, 8)}
                              </a>
                            ) : (
                              "—"
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {exampleKeys.length > 0 && (
            <div style={{ marginTop: "1rem" }}>
              <h4>Generated Integration Examples (Synthetic Inputs Only)</h4>
              <div className="eda-tabs" role="tablist" aria-label="Integration example snippets">
                {exampleKeys.map((key) => (
                  <button
                    key={key}
                    type="button"
                    role="tab"
                    aria-selected={activeExampleKey === key}
                    className={`eda-tab ${activeExampleKey === key ? "active" : ""}`}
                    onClick={() => setActiveExampleKey(key)}
                  >
                    {key}
                  </button>
                ))}
              </div>
              <pre className="inference-code-block">{examples[activeExampleKey]}</pre>
            </div>
          )}
        </>
      )}
    </section>
  );
}

export default ModelExportPanel;
