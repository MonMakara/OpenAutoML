import { useCallback, useEffect, useState } from "react";

import {
  explainModelVersionPrediction,
  getModelVersionInputSchema,
  predictModelVersion,
} from "../../services/inferenceApi.js";
import { getRegisteredModel, listRegisteredModels } from "../../services/lifecycleApi.js";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import "../lifecycle/lifecycle.css";
import BatchPredictionPanel from "./BatchPredictionPanel.jsx";
import InferenceHistoryPanel from "./InferenceHistoryPanel.jsx";
import PredictionResultView from "./PredictionResultView.jsx";
import SinglePredictionForm from "./SinglePredictionForm.jsx";
import "./inference.css";

const DEFAULT_API = {
  listRegisteredModels,
  getRegisteredModel,
  getModelVersionInputSchema,
  predictModelVersion,
  explainModelVersionPrediction,
};

function PredictionWorkspacePage({
  api = DEFAULT_API,
  renderBatchTab,
  renderHistoryTab,
}) {
  const [models, setModels] = useState([]);
  const [selectedModelId, setSelectedModelId] = useState("");
  const [versions, setVersions] = useState([]);
  const [selectedVersionId, setSelectedVersionId] = useState("");
  const [schema, setSchema] = useState(null);
  const [activeTab, setActiveTab] = useState("single");
  const [lastSubmittedFeatures, setLastSubmittedFeatures] = useState(null);
  const [predictionResult, setPredictionResult] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [explaining, setExplaining] = useState(false);
  const [error, setError] = useState("");

  const loadModels = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const res = await api.listRegisteredModels({ limit: 50, offset: 0 }, { signal });
        if (signal?.aborted) return;
        const items = res?.items || [];
        setModels(items);
        if (items.length > 0 && !selectedModelId) {
          setSelectedModelId(items[0].id);
        }
      } catch (err) {
        if (err?.name !== "AbortError") {
          setError(err?.message || "Failed to load registered models.");
        }
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, selectedModelId]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadModels(controller.signal);
    return () => controller.abort();
  }, [loadModels]);

  useEffect(() => {
    if (!selectedModelId) {
      setVersions([]);
      setSelectedVersionId("");
      return undefined;
    }
    const controller = new AbortController();
    async function loadDetail() {
      setError("");
      try {
        const detail = await api.getRegisteredModel(selectedModelId, { signal: controller.signal });
        if (controller.signal.aborted) return;
        const vers = (detail?.versions || []).filter((v) => v.lifecycle_state !== "archived");
        setVersions(vers);
        const preferredOrLatest =
          vers.find((v) => v.id === detail.preferred_version_id) || vers[0] || null;
        setSelectedVersionId(preferredOrLatest?.id || "");
      } catch (err) {
        if (err?.name !== "AbortError") {
          setError(err?.message || "Failed to load model versions.");
        }
      }
    }
    loadDetail();
    return () => controller.abort();
  }, [api, selectedModelId]);

  useEffect(() => {
    if (!selectedVersionId) {
      setSchema(null);
      return undefined;
    }
    const controller = new AbortController();
    async function loadSchema() {
      setError("");
      setPredictionResult(null);
      setExplanation(null);
      try {
        const res = await api.getModelVersionInputSchema(
          selectedVersionId,
          {},
          { signal: controller.signal }
        );
        if (!controller.signal.aborted) {
          setSchema(res);
        }
      } catch (err) {
        if (err?.name !== "AbortError") {
          setError(err?.message || "Failed to load model input schema.");
        }
      }
    }
    loadSchema();
    return () => controller.abort();
  }, [api, selectedVersionId]);

  async function handlePredict(payload) {
    if (!selectedVersionId) return;
    setSubmitting(true);
    setError("");
    setExplanation(null);
    try {
      const res = await api.predictModelVersion(selectedVersionId, payload);
      setLastSubmittedFeatures(payload.features);
      setPredictionResult(res);
    } catch (err) {
      setError(err?.message || "Prediction request failed.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleExplain() {
    if (!selectedVersionId || !lastSubmittedFeatures) return;
    setExplaining(true);
    setError("");
    try {
      const res = await api.explainModelVersionPrediction(selectedVersionId, {
        features: lastSubmittedFeatures,
        method: "auto",
      });
      setExplanation(res);
    } catch (err) {
      setError(err?.message || "Failed to generate local prediction explanation.");
    } finally {
      setExplaining(false);
    }
  }

  const selectedModel = models.find((m) => m.id === selectedModelId) || null;
  const selectedVersion = versions.find((v) => v.id === selectedVersionId) || null;

  return (
    <main>
      <nav className="detail-nav" aria-label="Prediction workspace navigation">
        <a href="#/" className="btn btn-secondary btn-sm">
          ← Dashboard
        </a>
        <a href="#/models" className="btn btn-secondary btn-sm">
          Model Registry
        </a>
        <a href="#/jobs" className="btn btn-secondary btn-sm">
          Job Center
        </a>
      </nav>

      <header className="detail-header">
        <div>
          <h1 className="detail-title">Local Model Predictions</h1>
          <p className="app-subtitle">
            Run validated single or batch predictions using verified registered OpenAutoML model
            versions with zero refitting.
          </p>
        </div>
      </header>

      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}

      {loading && (
        <section className="card" role="status">
          <p className="muted">Loading registered models...</p>
        </section>
      )}

      {!loading && models.length === 0 && (
        <section className="card">
          <h2>No Registered Models Available</h2>
          <p className="muted">
            Register a fitted classification or regression model in the Model Registry before
            running local predictions.
          </p>
          <a href="#/models" className="btn btn-primary btn-sm">
            Open Model Registry
          </a>
        </section>
      )}

      {!loading && models.length > 0 && (
        <>
          <section className="card">
            <div className="lifecycle-form-row">
              <div className="lifecycle-form-field">
                <label htmlFor="pred-model-select">Registered Model</label>
                <select
                  id="pred-model-select"
                  value={selectedModelId}
                  onChange={(e) => setSelectedModelId(e.target.value)}
                >
                  {models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name} ({m.problem_type.replaceAll("_", " ")} · target: {m.target_column})
                    </option>
                  ))}
                </select>
              </div>
              <div className="lifecycle-form-field">
                <label htmlFor="pred-version-select">Immutable Model Version</label>
                <select
                  id="pred-version-select"
                  value={selectedVersionId}
                  onChange={(e) => setSelectedVersionId(e.target.value)}
                >
                  {versions.map((v) => (
                    <option key={v.id} value={v.id}>
                      v{v.version_number} — {v.model_display_name} ({v.lifecycle_state})
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {selectedModel && selectedVersion && (
              <div className="muted" style={{ fontSize: "0.86rem" }}>
                Active target: <strong>{selectedModel.target_column}</strong> · Lifecycle:{" "}
                <span className={`lifecycle-pill lifecycle-pill-${selectedVersion.lifecycle_state}`}>
                  {selectedVersion.lifecycle_state}
                </span>
                {selectedVersion.user_limitations && (
                  <> · Known limitations: {selectedVersion.user_limitations}</>
                )}
              </div>
            )}
          </section>

          <div className="eda-tabs" role="tablist" aria-label="Prediction modes">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "single"}
              className={`eda-tab ${activeTab === "single" ? "active" : ""}`}
              onClick={() => setActiveTab("single")}
            >
              Single Prediction
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "batch"}
              className={`eda-tab ${activeTab === "batch" ? "active" : ""}`}
              onClick={() => setActiveTab("batch")}
            >
              Batch Prediction
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "history"}
              className={`eda-tab ${activeTab === "history" ? "active" : ""}`}
              onClick={() => setActiveTab("history")}
            >
              Prediction & Export History
            </button>
          </div>

          {activeTab === "single" && (
            <>
              <section className="card">
                <h2>Dynamic Input Form</h2>
                {!schema ? (
                  <p className="muted">Select an active model version to load its input schema.</p>
                ) : (
                  <SinglePredictionForm
                    schema={schema}
                    submitting={submitting}
                    onSubmit={handlePredict}
                  />
                )}
              </section>
              <PredictionResultView
                result={predictionResult}
                explanation={explanation}
                explaining={explaining}
                onExplain={handleExplain}
              />
            </>
          )}

          {activeTab === "batch" && (
            <section className="card">
              {renderBatchTab ? (
                renderBatchTab(selectedVersionId, schema)
              ) : (
                <BatchPredictionPanel modelVersionId={selectedVersionId} />
              )}
            </section>
          )}

          {activeTab === "history" && (
            <section className="card">
              {renderHistoryTab ? (
                renderHistoryTab(selectedVersionId)
              ) : (
                <InferenceHistoryPanel modelVersionId={selectedVersionId} />
              )}
            </section>
          )}
        </>
      )}
    </main>
  );
}

export default PredictionWorkspacePage;
