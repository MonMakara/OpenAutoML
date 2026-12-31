import { useEffect, useState } from "react";

import * as defaultExplainabilityApi from "../../services/explainabilityApi.js";
import { ExplainabilityChartView } from "./ExplainabilityCharts.jsx";
import "./explainability.css";

const SECTIONS = [
  { id: "overview", label: "Explainability Overview" },
  { id: "importance", label: "Feature Importance" },
  { id: "global_shap", label: "Global Explanations" },
  { id: "local", label: "Individual Explanations" },
  { id: "feature_effects", label: "Feature Effects" },
  { id: "pdp", label: "Partial Dependence" },
  { id: "ice", label: "ICE Analysis" },
  { id: "reports", label: "Explanation Reports" },
];

export default function ExplainabilityWorkspacePage({
  initialArtifactId = "",
  initialEvaluationId = "",
  api = defaultExplainabilityApi,
  chartsRenderer = null,
}) {
  const [methodsCatalog, setMethodsCatalog] = useState([]);
  const [catalogLoading, setCatalogLoading] = useState(true);
  const [catalogError, setCatalogError] = useState("");
  const [disclaimer, setDisclaimer] = useState(
    "Model explanations describe how the fitted pipeline uses input features to produce predictions. They do not establish causality, fairness, or real-world safety."
  );

  const [artifactId, setArtifactId] = useState(initialArtifactId);
  const [evaluationId, setEvaluationId] = useState(initialEvaluationId);
  const [artifactSource, setArtifactSource] = useState("training");
  const [selectedMethods, setSelectedMethods] = useState([
    "permutation_importance",
    "partial_dependence",
    "ice",
  ]);
  const [targetClass, setTargetClass] = useState("");
  const [pdpFeature, setPdpFeature] = useState("");
  const [iceFeature, setIceFeature] = useState("");
  const [gridResolution, setGridResolution] = useState(15);
  const [iceCentered, setIceCentered] = useState(false);

  const [activeSection, setActiveSection] = useState("overview");
  const [runLoading, setRunLoading] = useState(false);
  const [runError, setRunError] = useState("");
  const [runSummary, setRunSummary] = useState(null);
  const [sectionPayloads, setSectionPayloads] = useState({});

  const [localRowIndex, setLocalRowIndex] = useState("");
  const [localMethod, setLocalMethod] = useState("auto");
  const [localLoading, setLocalLoading] = useState(false);
  const [localError, setLocalError] = useState("");
  const [localResult, setLocalResult] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    async function loadMethods() {
      setCatalogLoading(true);
      setCatalogError("");
      try {
        const res = await api.listExplainabilityMethods({ signal: controller.signal });
        setMethodsCatalog(Array.isArray(res?.methods) ? res.methods : []);
        if (res?.non_causal_disclaimer) {
          setDisclaimer(res.non_causal_disclaimer);
        }
      } catch (err) {
        if (err?.name !== "AbortError") {
          setCatalogError(err?.message || "Failed to load explainability methods.");
        }
      } finally {
        setCatalogLoading(false);
      }
    }
    loadMethods();
    return () => controller.abort();
  }, [api]);

  function toggleMethod(methodId) {
    setSelectedMethods((prev) =>
      prev.includes(methodId) ? prev.filter((id) => id !== methodId) : [...prev, methodId]
    );
  }

  async function handleRunExplanations(event) {
    event.preventDefault();
    if (!artifactId.trim() && !evaluationId.trim()) {
      setRunError("Please enter a valid model artifact ID or evaluation ID.");
      return;
    }
    if (selectedMethods.length === 0) {
      setRunError("Select at least one explanation method.");
      return;
    }

    setRunLoading(true);
    setRunError("");
    try {
      const payload = {
        artifact_id: artifactId.trim() || null,
        evaluation_id: evaluationId.trim() || null,
        artifact_source: artifactSource,
        methods: selectedMethods,
        target_class: targetClass.trim() || null,
        pdp_features: pdpFeature.trim() ? [pdpFeature.trim()] : [],
        pdp_grid_resolution: Number(gridResolution) || 15,
        ice_feature: iceFeature.trim() || null,
        ice_centered: Boolean(iceCentered),
      };
      const summary = await api.createExplainabilityRun(payload);
      setRunSummary(summary);
      const loaded = {};
      const sections = summary.available_sections || [];
      if (
        sections.some((s) =>
          ["native_importance", "linear_coefficients", "permutation_importance"].includes(s)
        )
      ) {
        const imp = await api.getExplainabilityImportance(summary.run_id);
        Object.assign(loaded, imp.results || {});
      }
      if (sections.includes("shap")) {
        const shp = await api.getExplainabilityShap(summary.run_id);
        Object.assign(loaded, shp.results || {});
      }
      if (sections.includes("partial_dependence")) {
        const pdp = await api.getExplainabilityPartialDependence(summary.run_id);
        Object.assign(loaded, pdp.results || {});
      }
      if (sections.includes("ice")) {
        const ice = await api.getExplainabilityIce(summary.run_id);
        Object.assign(loaded, ice.results || {});
      }
      setSectionPayloads(loaded);
    } catch (err) {
      setRunError(err?.message || "Explainability run failed.");
    } finally {
      setRunLoading(false);
    }
  }

  async function handleRunLocal(event) {
    event.preventDefault();
    if (!artifactId.trim() && !evaluationId.trim()) {
      setLocalError("Please enter a valid model artifact ID or evaluation ID.");
      return;
    }
    const parsedRow = Number(localRowIndex);
    if (localRowIndex.trim() === "" || Number.isNaN(parsedRow) || parsedRow < 0) {
      setLocalError("Enter a non-negative development row index.");
      return;
    }

    setLocalLoading(true);
    setLocalError("");
    try {
      const res = await api.explainLocalPrediction({
        artifact_id: artifactId.trim() || null,
        evaluation_id: evaluationId.trim() || null,
        artifact_source: artifactSource,
        row_index: Math.floor(parsedRow),
        method: localMethod,
        target_class: targetClass.trim() || null,
      });
      setLocalResult(res);
    } catch (err) {
      setLocalError(err?.message || "Local explanation failed.");
    } finally {
      setLocalLoading(false);
    }
  }

  const importanceData =
    sectionPayloads.permutation_importance ||
    sectionPayloads.native_importance ||
    sectionPayloads.linear_coefficients ||
    null;

  function renderSectionChart(sectionKey, payload) {
    if (chartsRenderer) {
      return chartsRenderer(sectionKey, payload);
    }
    return <ExplainabilityChartView sectionKey={sectionKey} payload={payload} />;
  }

  return (
    <main className="xai-workspace">
      <header className="xai-header">
        <div>
          <h1>Explainable AI (XAI) Workspace</h1>
          <p className="xai-meta-note">
            Inspect global feature importance, linear coefficients, SHAP, partial dependence, ICE,
            and local prediction explanations on permitted development data.
          </p>
        </div>
        <div className="xai-tabs" style={{ margin: 0 }}>
          <a href="#/" className="xai-tab">
            Dashboard
          </a>
          <a href="#/evaluations" className="xai-tab">
            Evaluations
          </a>
        </div>
      </header>

      <div className="xai-banner" role="status">
        <strong>Governance Notice:</strong> {disclaimer}
      </div>

      {catalogError && (
        <div className="xai-banner xai-banner--error" role="alert">
          {catalogError}
        </div>
      )}

      <form className="xai-card" onSubmit={handleRunExplanations}>
        <h2>1. Select Trusted Model Artifact &amp; Methods</h2>
        <div className="xai-controls">
          <label className="xai-field">
            <span>Model Artifact ID</span>
            <input
              type="text"
              value={artifactId}
              onChange={(e) => setArtifactId(e.target.value)}
              placeholder="e.g. artifact UUID"
              aria-label="Model Artifact ID"
            />
          </label>
          <label className="xai-field">
            <span>Evaluation ID (Optional)</span>
            <input
              type="text"
              value={evaluationId}
              onChange={(e) => setEvaluationId(e.target.value)}
              placeholder="e.g. Milestone 9 evaluation UUID"
              aria-label="Evaluation ID"
            />
          </label>
          <label className="xai-field">
            <span>Artifact Source</span>
            <select
              value={artifactSource}
              onChange={(e) => setArtifactSource(e.target.value)}
              aria-label="Artifact Source"
            >
              <option value="training">Supervised Training</option>
              <option value="optimization">Hyperparameter Optimization</option>
            </select>
          </label>
          <label className="xai-field">
            <span>Target Class (Optional)</span>
            <input
              type="text"
              value={targetClass}
              onChange={(e) => setTargetClass(e.target.value)}
              placeholder="Classification class name"
            />
          </label>
          <label className="xai-field">
            <span>PDP Feature (Optional)</span>
            <input
              type="text"
              value={pdpFeature}
              onChange={(e) => setPdpFeature(e.target.value)}
              placeholder="Defaults to first feature"
            />
          </label>
          <label className="xai-field">
            <span>ICE Feature (Optional)</span>
            <input
              type="text"
              value={iceFeature}
              onChange={(e) => setIceFeature(e.target.value)}
              placeholder="Defaults to first feature"
            />
          </label>
          <label className="xai-field">
            <span>Grid Resolution</span>
            <input
              type="number"
              min={2}
              max={50}
              value={gridResolution}
              onChange={(e) => setGridResolution(e.target.value)}
            />
          </label>
        </div>

        <label style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}>
          <input
            type="checkbox"
            checked={iceCentered}
            onChange={(e) => setIceCentered(e.target.checked)}
          />
          <span>Center ICE curves (c-ICE)</span>
        </label>

        {catalogLoading ? (
          <p role="status">Loading explanation methods...</p>
        ) : (
          <div className="xai-methods-grid">
            {methodsCatalog
              .filter((m) => m.id !== "lime")
              .map((m) => {
                const disabled = m.available === false;
                return (
                  <label
                    key={m.id}
                    className={`xai-method-item ${disabled ? "xai-method-item--disabled" : ""}`}
                  >
                    <input
                      type="checkbox"
                      disabled={disabled}
                      checked={selectedMethods.includes(m.id)}
                      onChange={() => toggleMethod(m.id)}
                    />{" "}
                    <strong>{m.display_name}</strong>
                    <div className="xai-meta-note">
                      {disabled ? m.dependency_note || "Unavailable" : m.description}
                    </div>
                  </label>
                );
              })}
          </div>
        )}

        <div style={{ marginTop: "1rem" }}>
          <button type="submit" disabled={runLoading}>
            {runLoading ? "Computing Explanations..." : "Run Explanations"}
          </button>
        </div>

        {runError && (
          <div className="xai-banner xai-banner--error" role="alert" style={{ marginTop: "0.75rem" }}>
            {runError}
          </div>
        )}
      </form>

      <nav className="xai-tabs" aria-label="Explainability Sections">
        {SECTIONS.map((sec) => (
          <button
            key={sec.id}
            type="button"
            className={`xai-tab ${activeSection === sec.id ? "xai-tab--active" : ""}`}
            onClick={() => setActiveSection(sec.id)}
          >
            {sec.label}
          </button>
        ))}
      </nav>

      {activeSection === "overview" && (
        <section className="xai-card" aria-label="Explainability Overview">
          <h2>Explainability Overview &amp; Evidence-Based Insights</h2>
          {!runSummary ? (
            <p className="xai-meta-note">
              Run explanations above to inspect model behavior, feature lineage, and insights.
            </p>
          ) : (
            <>
              <p>
                <strong>Model:</strong> {runSummary.model_display_name} ({runSummary.problem_type})
                {" · "}
                <strong>Background sample:</strong>{" "}
                {runSummary.data_selection?.background?.sample_size ?? 0} rows (
                {runSummary.data_selection?.background?.partition})
              </p>
              <ul className="xai-insight-list">
                {(runSummary.insights || []).map((ins, idx) => (
                  <li key={`${ins.method}-${idx}`} className="xai-insight-item">
                    <strong>[{ins.method}]</strong> {ins.summary}
                    <div className="xai-meta-note">
                      Output space: {ins.output_space} · Limitation: {ins.limitation}
                    </div>
                  </li>
                ))}
              </ul>
            </>
          )}
        </section>
      )}

      {activeSection === "importance" && (
        <section className="xai-card" aria-label="Feature Importance">
          <h2>Feature Importance &amp; Linear Coefficients</h2>
          {!importanceData ? (
            <p className="xai-meta-note">No feature importance section computed yet.</p>
          ) : (
            renderSectionChart("importance", sectionPayloads)
          )}
        </section>
      )}

      {activeSection === "global_shap" && (
        <section className="xai-card" aria-label="Global Explanations">
          <h2>Global SHAP Explanations</h2>
          {!sectionPayloads.shap ? (
            <p className="xai-meta-note">
              SHAP summary is unavailable or was not included in this run.
            </p>
          ) : (
            renderSectionChart("shap", sectionPayloads.shap)
          )}
        </section>
      )}

      {activeSection === "local" && (
        <section className="xai-card" aria-label="Individual Explanations">
          <h2>Individual Prediction Explanation</h2>
          <form onSubmit={handleRunLocal} className="xai-controls">
            <label className="xai-field">
              <span>Development Row Index</span>
              <input
                type="number"
                min={0}
                value={localRowIndex}
                onChange={(e) => setLocalRowIndex(e.target.value)}
                placeholder="e.g. 0"
                aria-label="Development Row Index"
              />
            </label>
            <label className="xai-field">
              <span>Local Method</span>
              <select
                value={localMethod}
                onChange={(e) => setLocalMethod(e.target.value)}
                aria-label="Local Method"
              >
                <option value="auto">Auto (Best Available)</option>
                <option value="linear_contribution">Linear Contributions</option>
                <option value="local_marginal_sensitivity">Local Marginal Sensitivity</option>
                <option value="shap">SHAP (Optional)</option>
                <option value="lime">LIME (Optional)</option>
              </select>
            </label>
            <div style={{ display: "flex", alignItems: "flex-end" }}>
              <button type="submit" disabled={localLoading}>
                {localLoading ? "Explaining..." : "Explain Observation"}
              </button>
            </div>
          </form>
          {localError && (
            <div className="xai-banner xai-banner--error" role="alert">
              {localError}
            </div>
          )}
          {localResult && (
            <div>
              <p>
                <strong>Prediction:</strong> {String(localResult.predicted_value)} ·{" "}
                <strong>Output Space:</strong> {localResult.output_space} ·{" "}
                <strong>Method:</strong> {localResult.method}
              </p>
              {renderSectionChart("local", localResult)}
            </div>
          )}
        </section>
      )}

      {activeSection === "feature_effects" && (
        <section className="xai-card" aria-label="Feature Effects">
          <h2>Feature Lineage &amp; Effects</h2>
          {!runSummary ? (
            <p className="xai-meta-note">Run explanations to inspect feature lineage.</p>
          ) : (
            <pre>{JSON.stringify(runSummary.feature_lineage || [], null, 2)}</pre>
          )}
        </section>
      )}

      {activeSection === "pdp" && (
        <section className="xai-card" aria-label="Partial Dependence">
          <h2>Partial Dependence Analysis</h2>
          {!sectionPayloads.partial_dependence ? (
            <p className="xai-meta-note">No partial dependence section computed yet.</p>
          ) : (
            renderSectionChart("pdp", sectionPayloads.partial_dependence)
          )}
        </section>
      )}

      {activeSection === "ice" && (
        <section className="xai-card" aria-label="ICE Analysis">
          <h2>Individual Conditional Expectation (ICE)</h2>
          {!sectionPayloads.ice ? (
            <p className="xai-meta-note">No ICE section computed yet.</p>
          ) : (
            renderSectionChart("ice", sectionPayloads.ice)
          )}
        </section>
      )}

      {activeSection === "reports" && (
        <section className="xai-card" aria-label="Explanation Reports">
          <h2>Explanation Reports</h2>
          {!runSummary ? (
            <p className="xai-meta-note">
              Run explanations above to generate downloadable JSON, CSV, HTML, and Markdown reports.
            </p>
          ) : (
            <>
              <div style={{ display: "flex", flexWrap: "wrap", gap: "0.6rem" }}>
                {["json", "csv", "html", "markdown"].map((fmt) => (
                  <a
                    key={fmt}
                    href={
                      api.getExplainabilityReportUrl
                        ? api.getExplainabilityReportUrl(runSummary.run_id, fmt)
                        : "#/explainability"
                    }
                    className="xai-tab"
                  >
                    Download {fmt.toUpperCase()}
                  </a>
                ))}
              </div>
              {runSummary.evaluation_id && (
                <div style={{ marginTop: "1rem" }}>
                  <h3>Combined Evaluation &amp; Explanation Report</h3>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: "0.6rem" }}>
                    {["json", "html", "markdown"].map((fmt) => (
                      <a
                        key={`comb-${fmt}`}
                        href={
                          api.getCombinedReportUrl
                            ? api.getCombinedReportUrl(runSummary.run_id, fmt)
                            : "#/explainability"
                        }
                        className="xai-tab"
                      >
                        Combined {fmt.toUpperCase()}
                      </a>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </section>
      )}
    </main>
  );
}
