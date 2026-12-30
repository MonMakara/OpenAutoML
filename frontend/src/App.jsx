import { useEffect, useState } from "react";

import DatasetDetailPage from "./features/dataset-inspection/DatasetDetailPage.jsx";
import EdaWorkspacePage from "./features/eda/EdaWorkspacePage.jsx";
import ExperimentManagementPage from "./features/experiments/ExperimentManagementPage.jsx";
import PreprocessingWorkspacePage from "./features/preprocessing/PreprocessingWorkspacePage.jsx";
import DashboardPage from "./pages/DashboardPage.jsx";
import "./App.css";

function parseRouteFromHash(hash) {
  const value = hash || "";
  if (/^#\/experiments(?:[/?#]|$)/.test(value)) {
    return { view: "experiments", datasetId: null };
  }
  const prepMatch = value.match(/^#\/datasets\/([^/?#]+)\/preprocessing(?:[/?#]|$)/);
  if (prepMatch) {
    return { view: "preprocessing", datasetId: decodeURIComponent(prepMatch[1]) };
  }
  const edaMatch = value.match(/^#\/datasets\/([^/?#]+)\/eda(?:[/?#]|$)/);
  if (edaMatch) {
    return { view: "eda", datasetId: decodeURIComponent(edaMatch[1]) };
  }
  const detailMatch = value.match(/^#\/datasets\/([^/?#]+)/);
  if (detailMatch) {
    return { view: "detail", datasetId: decodeURIComponent(detailMatch[1]) };
  }
  return { view: "dashboard", datasetId: null };
}

function App() {
  const [route, setRoute] = useState(() => parseRouteFromHash(window.location.hash));

  useEffect(() => {
    function handleHashChange() {
      setRoute(parseRouteFromHash(window.location.hash));
    }
    window.addEventListener("hashchange", handleHashChange);
    return () => window.removeEventListener("hashchange", handleHashChange);
  }, []);

  return (
    <div className="app-shell">
      {route.view === "experiments" && <ExperimentManagementPage />}
      {route.view === "preprocessing" && (
        <PreprocessingWorkspacePage
          key={`prep-${route.datasetId}`}
          datasetId={route.datasetId}
        />
      )}
      {route.view === "eda" && (
        <EdaWorkspacePage key={`eda-${route.datasetId}`} datasetId={route.datasetId} />
      )}
      {route.view === "detail" && (
        <DatasetDetailPage key={`detail-${route.datasetId}`} datasetId={route.datasetId} />
      )}
      {route.view === "dashboard" && <DashboardPage />}
    </div>
  );
}

export default App;
