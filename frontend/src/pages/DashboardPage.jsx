import { useEffect, useState } from "react";

import StatusBadge from "../components/StatusBadge.jsx";
import DatasetManagementSection from "../features/dataset-management/DatasetManagementSection.jsx";
import { fetchHealth } from "../services/api.js";

function DashboardPage() {
  const [health, setHealth] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const controller = new AbortController();

    async function loadHealth() {
      try {
        const data = await fetchHealth({ signal: controller.signal });
        setHealth(data);
      } catch (err) {
        if (err.name === "AbortError") {
          return;
        }
        setError(err.message || "Could not connect to the backend API.");
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      }
    }

    loadHealth();
    return () => {
      controller.abort();
    };
  }, []);

  const badgeStatus = loading ? "loading" : error ? "error" : "ok";
  const badgeLabel = loading
    ? "Checking backend..."
    : error
      ? "Backend offline"
      : `Backend online (v${health.version})`;

  return (
    <main>
      <header className="app-header">
        <div>
          <h1 className="app-title">OpenAutoML</h1>
          <p className="app-subtitle">
            Open-source Automated Machine Learning for tabular datasets
          </p>
        </div>
        <div className="eda-header-actions">
          <a href="#/predictions" className="btn btn-secondary btn-sm">
            Predictions
          </a>
          <a href="#/reproducibility" className="btn btn-secondary btn-sm">
            Reproducibility
          </a>
          <a href="#/models" className="btn btn-secondary btn-sm">
            Model Registry
          </a>
          <a href="#/jobs" className="btn btn-secondary btn-sm">
            Job Center
          </a>
          <a href="#/system/resources" className="btn btn-secondary btn-sm">
            System Resources
          </a>
          <a href="#/explainability" className="btn btn-secondary btn-sm">
            Explainable AI
          </a>
          <a href="#/evaluations" className="btn btn-secondary btn-sm">
            Evaluations
          </a>
          <a href="#/optimization/new" className="btn btn-secondary btn-sm">
            Optimize Models
          </a>
          <a href="#/training/new" className="btn btn-secondary btn-sm">
            Train Models
          </a>
          <a href="#/experiments" className="btn btn-primary btn-sm">
            ML Experiments
          </a>
          <StatusBadge status={badgeStatus} label={badgeLabel} />
        </div>
      </header>

      <section className="card">
        <h2>Backend Status</h2>
        {loading && <p className="muted">Connecting to FastAPI backend...</p>}
        {error && (
          <p className="error-text" role="alert">
            {error}. Make sure the FastAPI server is running on port 8000.
          </p>
        )}
        {health && (
          <p>
            Connected to <strong>{health.app}</strong> API (version{" "}
            <code>{health.version}</code>).
          </p>
        )}
      </section>

      <DatasetManagementSection />
    </main>
  );
}

export default DashboardPage;
