import { useEffect, useState } from "react";

import StatusBadge from "../components/StatusBadge.jsx";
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
        <StatusBadge status={badgeStatus} label={badgeLabel} />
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

      <section className="card">
        <h2>Getting Started</h2>
        <p className="muted">
          Project foundation is initialized. Dataset upload, preview, and
          analysis endpoints will be connected in the next milestone.
        </p>
      </section>
    </main>
  );
}

export default DashboardPage;
