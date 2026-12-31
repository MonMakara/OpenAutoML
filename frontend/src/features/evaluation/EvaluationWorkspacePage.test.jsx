import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import EvaluationWorkspacePage from "./EvaluationWorkspacePage.jsx";

const MOCK_EVAL = {
  id: "eval-1",
  experiment_id: "exp-1",
  experiment_name: "Churn Exp",
  dataset_id: "ds-1",
  dataset_name: "churn.csv",
  split_id: "sp-1",
  artifact_id: "art-1",
  model_id: "logistic_regression",
  display_name: "Logistic Regression",
  name: "Final Held-Out Evaluation",
  problem_type: "binary_classification",
  evaluation_source: "held_out_test",
  primary_metric: "f1",
  primary_metric_value: 0.86,
  status: "completed",
  is_immutable: true,
  n_observations: 40,
  duration_seconds: 0.45,
  insights: [
    {
      id: "ins-1",
      severity: "info",
      title: "Model improves over baseline on f1",
      supporting_metric: "f1",
      evaluation_source: "held_out_test",
      explanation: "F1 improved by +0.30.",
      limitations: "Does not certify deployment safety.",
      suggested_investigation: "Inspect confusion matrix.",
    },
  ],
  test_reuse_summary: {
    previously_evaluated: true,
    prior_evaluation_count: 1,
    warning: "This held-out test partition has already been evaluated 1 time(s).",
  },
  warnings: [],
};

describe("EvaluationWorkspacePage", () => {
  it("renders source badges, reuse warning, reports links, baseline/uncertainty, and insights", async () => {
    const api = {
      fetchModelEvaluation: vi.fn().mockResolvedValue(MOCK_EVAL),
      fetchEvaluationStatus: vi.fn(),
      fetchEvaluationMetrics: vi.fn().mockResolvedValue({ metrics: { f1: { value: 0.86 } } }),
      fetchEvaluationDiagnostics: vi.fn().mockResolvedValue({
        generalization: {
          primary_metric: "f1",
          direction: "maximize",
          scores_by_source: { cross_validation_mean: 0.84, held_out_test: 0.86 },
          caveat: "Generalization caveat.",
        },
        baseline_comparison: {
          baseline_name: "DummyClassifier",
          primary_metric: "f1",
          primary_comparison: { candidate_value: 0.86, baseline_value: 0.56, absolute_improvement: 0.3 },
          deployment_caveat: "Beating baseline does not prove deployment readiness.",
        },
        uncertainty: {
          bootstrap_ci: { available: true, point_estimate: 0.86, ci_lower: 0.79, ci_upper: 0.92, bootstrap_standard_error: 0.03 },
          cv_fold_dispersion: { available: true, fold_count: 5, mean: 0.84, standard_deviation: 0.02, min: 0.81, max: 0.87, naive_ci_omitted_reason: "Correlated folds." },
        },
      }),
      cancelModelEvaluation: vi.fn(),
    };

    render(<EvaluationWorkspacePage evaluationId="eval-1" api={api} />);

    await waitFor(() => {
      expect(screen.getByText("Final Held-Out Evaluation")).toBeInTheDocument();
    });
    expect(screen.getByText(/Held-Out Test Reuse Warning/i)).toBeInTheDocument();
    expect(screen.getByText(/Immutable Final Record/i)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /JSON Report/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Printable HTML/i })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Baseline & Uncertainty/i }));
    expect(screen.getByText(/DummyClassifier/i)).toBeInTheDocument();
    expect(screen.getByText(/Correlated folds/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Insights \(1\)/i }));
    expect(screen.getByText(/Model improves over baseline on f1/i)).toBeInTheDocument();
  });
});
