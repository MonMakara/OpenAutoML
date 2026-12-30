import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import OptimizationChartsPanel from "./OptimizationChartsPanel.jsx";

const MOCK_RESULTS = {
  id: "opt-1",
  primary_metric: "f1",
  direction: "maximize",
  best_trial_id: "t-2",
  ranking: {
    primary_metric: "f1",
    direction: "maximize",
    history: [
      {
        trial_number: 1,
        model_id: "logistic_regression",
        display_name: "Logistic Regression",
        status: "completed",
        score: 0.78,
        best_so_far: 0.78,
        is_baseline: false,
        is_default_reference: true,
      },
      {
        trial_number: 2,
        model_id: "logistic_regression",
        display_name: "Logistic Regression",
        status: "completed",
        score: 0.85,
        best_so_far: 0.85,
        is_baseline: false,
        is_default_reference: false,
      },
    ],
    model_comparison: [
      {
        model_id: "logistic_regression",
        display_name: "Logistic Regression",
        default_score: 0.78,
        optimized_score: 0.85,
        baseline_score: 0.5,
      },
    ],
    duration_by_model: [
      {
        model_id: "logistic_regression",
        display_name: "Logistic Regression",
        trial_count: 2,
        mean_duration_seconds: 0.25,
        total_duration_seconds: 0.5,
      },
    ],
    parameter_importance: {
      logistic_regression: {
        available: true,
        completed_trials: 8,
        disclaimer: "Non-causal associative ranking only.",
        parameters: [
          {
            parameter: "C",
            importance_score: 0.82,
            method: "spearman_abs_rank_corr",
            observed_trials: 8,
          },
        ],
      },
    },
  },
  trials: [
    {
      id: "t-1",
      trial_number: 1,
      model_id: "logistic_regression",
      display_name: "Logistic Regression",
      is_baseline: false,
      status: "completed",
      primary_metric_value: 0.78,
      hyperparameters: { C: 1.0, solver: "lbfgs" },
      fold_results: [
        { fold_index: 0, status: "completed", metrics: { f1: 0.76 } },
        { fold_index: 1, status: "completed", metrics: { f1: 0.8 } },
      ],
    },
    {
      id: "t-2",
      trial_number: 2,
      model_id: "logistic_regression",
      display_name: "Logistic Regression",
      is_baseline: false,
      status: "completed",
      primary_metric_value: 0.85,
      hyperparameters: { C: 5.0, solver: "lbfgs" },
      fold_results: [
        { fold_index: 0, status: "completed", metrics: { f1: 0.84 } },
        { fold_index: 1, status: "completed", metrics: { f1: 0.86 } },
      ],
    },
  ],
};

describe("OptimizationChartsPanel", () => {
  it("renders optimization history SVG, parameter effect, non-causal importance, duration, and fold stability", () => {
    render(<OptimizationChartsPanel resultsData={MOCK_RESULTS} />);

    expect(screen.getByRole("img", { name: /Optimization history chart/i })).toBeInTheDocument();
    expect(screen.getByText(/Hyperparameter Effect/i)).toBeInTheDocument();
    expect(screen.getByText(/Non-causal associative ranking only/i)).toBeInTheDocument();
    expect(screen.getByText(/Mean Trial Duration by Model/i)).toBeInTheDocument();
    expect(screen.getByText(/Default vs\. Optimized vs\. Baseline/i)).toBeInTheDocument();
    expect(screen.getByText(/Validation Fold Stability/i)).toBeInTheDocument();
  });

  it("displays an honest insufficiency message when fewer than 6 trials exist for importance", () => {
    const lowTrialsResults = {
      ...MOCK_RESULTS,
      ranking: {
        ...MOCK_RESULTS.ranking,
        parameter_importance: {
          logistic_regression: {
            available: false,
            completed_trials: 2,
            reason: "Requires at least 6 completed trials (only 2 completed).",
          },
        },
      },
    };
    render(<OptimizationChartsPanel resultsData={lowTrialsResults} />);
    expect(screen.getByText(/Requires at least 6 completed trials/i)).toBeInTheDocument();
  });
});
