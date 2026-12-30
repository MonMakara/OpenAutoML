import { useEffect, useState } from "react";

import DatasetDetailPage from "./features/dataset-inspection/DatasetDetailPage.jsx";
import DashboardPage from "./pages/DashboardPage.jsx";
import "./App.css";

function parseDatasetIdFromHash(hash) {
  const match = (hash || "").match(/^#\/datasets\/([^/?#]+)/);
  return match ? decodeURIComponent(match[1]) : null;
}

function App() {
  const [selectedDatasetId, setSelectedDatasetId] = useState(() =>
    parseDatasetIdFromHash(window.location.hash)
  );

  useEffect(() => {
    function handleHashChange() {
      setSelectedDatasetId(parseDatasetIdFromHash(window.location.hash));
    }
    window.addEventListener("hashchange", handleHashChange);
    return () => window.removeEventListener("hashchange", handleHashChange);
  }, []);

  return (
    <div className="app-shell">
      {selectedDatasetId ? (
        <DatasetDetailPage key={selectedDatasetId} datasetId={selectedDatasetId} />
      ) : (
        <DashboardPage />
      )}
    </div>
  );
}

export default App;
