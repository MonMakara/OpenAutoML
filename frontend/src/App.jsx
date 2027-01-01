import { useEffect, useState } from "react";

import DatasetDetailPage from "./features/dataset-inspection/DatasetDetailPage.jsx";
import EdaWorkspacePage from "./features/eda/EdaWorkspacePage.jsx";
import EvaluationHistoryPage from "./features/evaluation/EvaluationHistoryPage.jsx";
import EvaluationWorkspacePage from "./features/evaluation/EvaluationWorkspacePage.jsx";
import FinalEvaluationReviewPage from "./features/evaluation/FinalEvaluationReviewPage.jsx";
import ModelComparisonPage from "./features/evaluation/ModelComparisonPage.jsx";
import ExperimentManagementPage from "./features/experiments/ExperimentManagementPage.jsx";
import ExperimentWizardPage from "./features/experiments/ExperimentWizardPage.jsx";
import ExplainabilityWorkspacePage from "./features/explainability/ExplainabilityWorkspacePage.jsx";
import PredictionWorkspacePage from "./features/inference/PredictionWorkspacePage.jsx";
import JobCenterPage from "./features/jobs/JobCenterPage.jsx";
import JobDetailPage from "./features/jobs/JobDetailPage.jsx";
import SystemResourcesPage from "./features/jobs/SystemResourcesPage.jsx";
import ExperimentLifecyclePage from "./features/lifecycle/ExperimentLifecyclePage.jsx";
import ModelRegistryPage from "./features/lifecycle/ModelRegistryPage.jsx";
import ReproducibilityWorkspacePage from "./features/lifecycle/ReproducibilityWorkspacePage.jsx";
import OptimizationHistoryPage from "./features/optimization/OptimizationHistoryPage.jsx";
import OptimizationMonitorPage from "./features/optimization/OptimizationMonitorPage.jsx";
import OptimizationSetupPage from "./features/optimization/OptimizationSetupPage.jsx";
import PreprocessingWorkspacePage from "./features/preprocessing/PreprocessingWorkspacePage.jsx";
import ModelSelectionPage from "./features/training/ModelSelectionPage.jsx";
import TrainingHistoryPage from "./features/training/TrainingHistoryPage.jsx";
import TrainingRunMonitorPage from "./features/training/TrainingRunMonitorPage.jsx";
import DashboardPage from "./pages/DashboardPage.jsx";
import "./App.css";

function parseRouteFromHash(hash) {
  const value = hash || "";
  const [pathPart, queryPart] = value.split("?");
  const params = new URLSearchParams(queryPart || "");

  if (pathPart === "#/predictions") {
    return { view: "predictions", experimentId: null, datasetId: null, runId: null };
  }
  if (pathPart === "#/reproducibility") {
    return { view: "reproducibility", experimentId: null, datasetId: null, runId: null };
  }
  if (pathPart === "#/models") {
    return { view: "model_registry", experimentId: null, datasetId: null, runId: null };
  }
  if (pathPart === "#/system/resources") {
    return { view: "system_resources", experimentId: null, datasetId: null, runId: null };
  }
  if (pathPart === "#/jobs") {
    return { view: "jobs_center", experimentId: null, datasetId: null, runId: null };
  }
  const jobDetailMatch = pathPart.match(/^#\/jobs\/([^/?#]+)$/);
  if (jobDetailMatch) {
    return {
      view: "job_detail",
      experimentId: null,
      datasetId: null,
      runId: decodeURIComponent(jobDetailMatch[1]),
    };
  }
  if (pathPart === "#/explainability") {
    return {
      view: "explainability",
      experimentId: params.get("evaluationId") || null,
      datasetId: null,
      runId: params.get("artifactId") || null,
    };
  }
  if (pathPart === "#/evaluations") {
    return { view: "evaluation_history", experimentId: null, datasetId: null, runId: null };
  }
  if (pathPart === "#/evaluations/compare") {
    return { view: "evaluation_compare", experimentId: null, datasetId: null, runId: null };
  }
  if (pathPart === "#/evaluations/final") {
    return {
      view: "evaluation_final",
      experimentId: params.get("experimentId") || null,
      datasetId: null,
      runId: params.get("artifactId") || null,
    };
  }
  const evalMatch = pathPart.match(/^#\/evaluations\/([^/?#]+)$/);
  if (evalMatch) {
    return {
      view: "evaluation_detail",
      experimentId: null,
      datasetId: null,
      runId: decodeURIComponent(evalMatch[1]),
    };
  }
  if (pathPart === "#/optimization") {
    return { view: "optimization_history", experimentId: null, datasetId: null, runId: null };
  }
  if (pathPart === "#/optimization/new") {
    return {
      view: "optimization_new",
      experimentId: params.get("experimentId") || null,
      datasetId: null,
      runId: null,
    };
  }
  const optRunMatch = pathPart.match(/^#\/optimization\/([^/?#]+)$/);
  if (optRunMatch) {
    return {
      view: "optimization_run",
      experimentId: null,
      datasetId: null,
      runId: decodeURIComponent(optRunMatch[1]),
    };
  }
  if (pathPart === "#/training") {
    return { view: "training_history", experimentId: null, datasetId: null, runId: null };
  }
  if (pathPart === "#/training/new") {
    return {
      view: "training_new",
      experimentId: params.get("experimentId") || null,
      datasetId: null,
      runId: null,
    };
  }
  const trainRunMatch = pathPart.match(/^#\/training\/([^/?#]+)$/);
  if (trainRunMatch) {
    return {
      view: "training_run",
      experimentId: null,
      datasetId: null,
      runId: decodeURIComponent(trainRunMatch[1]),
    };
  }
  if (pathPart === "#/experiments/new") {
    return {
      view: "experiment_wizard",
      experimentId: null,
      datasetId: params.get("datasetId") || null,
    };
  }
  const expHubMatch = pathPart.match(/^#\/experiments\/([^/?#]+)\/hub$/);
  if (expHubMatch) {
    return {
      view: "experiment_hub",
      experimentId: decodeURIComponent(expHubMatch[1]),
      datasetId: null,
    };
  }
  const expEditMatch = pathPart.match(/^#\/experiments\/([^/?#]+)$/);
  if (expEditMatch) {
    return {
      view: "experiment_wizard",
      experimentId: decodeURIComponent(expEditMatch[1]),
      datasetId: null,
    };
  }
  if (pathPart === "#/experiments") {
    return { view: "experiments", datasetId: null, experimentId: null };
  }
  const prepMatch = pathPart.match(/^#\/datasets\/([^/?#]+)\/preprocessing$/);
  if (prepMatch) {
    return { view: "preprocessing", datasetId: decodeURIComponent(prepMatch[1]), experimentId: null };
  }
  const edaMatch = pathPart.match(/^#\/datasets\/([^/?#]+)\/eda$/);
  if (edaMatch) {
    return { view: "eda", datasetId: decodeURIComponent(edaMatch[1]), experimentId: null };
  }
  const detailMatch = pathPart.match(/^#\/datasets\/([^/?#]+)$/);
  if (detailMatch) {
    return { view: "detail", datasetId: decodeURIComponent(detailMatch[1]), experimentId: null };
  }
  return { view: "dashboard", datasetId: null, experimentId: null };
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
      {route.view === "predictions" && <PredictionWorkspacePage />}
      {route.view === "reproducibility" && <ReproducibilityWorkspacePage />}
      {route.view === "model_registry" && <ModelRegistryPage />}
      {route.view === "system_resources" && <SystemResourcesPage />}
      {route.view === "jobs_center" && <JobCenterPage />}
      {route.view === "job_detail" && (
        <JobDetailPage key={`job-${route.runId}`} jobId={route.runId} />
      )}
      {route.view === "explainability" && (
        <ExplainabilityWorkspacePage
          key={`xai-${route.runId || ""}-${route.experimentId || ""}`}
          initialArtifactId={route.runId || ""}
          initialEvaluationId={route.experimentId || ""}
        />
      )}
      {route.view === "evaluation_detail" && (
        <EvaluationWorkspacePage key={`eval-${route.runId}`} evaluationId={route.runId} />
      )}
      {route.view === "evaluation_history" && <EvaluationHistoryPage />}
      {route.view === "evaluation_compare" && <ModelComparisonPage />}
      {route.view === "evaluation_final" && (
        <FinalEvaluationReviewPage
          key={`eval-final-${route.runId || ""}`}
          initialArtifactId={route.runId}
        />
      )}
      {route.view === "optimization_new" && (
        <OptimizationSetupPage
          key={`opt-new-${route.experimentId || ""}`}
          initialExperimentId={route.experimentId}
        />
      )}
      {route.view === "optimization_history" && <OptimizationHistoryPage />}
      {route.view === "optimization_run" && (
        <OptimizationMonitorPage key={`opt-run-${route.runId}`} runId={route.runId} />
      )}
      {route.view === "training_history" && <TrainingHistoryPage />}
      {route.view === "training_new" && (
        <ModelSelectionPage
          key={`train-new-${route.experimentId || ""}`}
          initialExperimentId={route.experimentId}
        />
      )}
      {route.view === "training_run" && (
        <TrainingRunMonitorPage key={`train-run-${route.runId}`} runId={route.runId} />
      )}
      {route.view === "experiments" && <ExperimentManagementPage />}
      {route.view === "experiment_hub" && (
        <ExperimentLifecyclePage
          key={`hub-${route.experimentId}`}
          experimentId={route.experimentId}
        />
      )}
      {route.view === "experiment_wizard" && (
        <ExperimentWizardPage
          key={`wiz-${route.experimentId || "new"}-${route.datasetId || ""}`}
          experimentId={route.experimentId}
          initialDatasetId={route.datasetId}
        />
      )}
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
