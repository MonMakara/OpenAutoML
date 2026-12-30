import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import OptimizationResultsPanel from "./OptimizationResultsPanel.jsx";

const MOCK_RESULTS = {
  id: "opt-run-99",
  experiment_id: "exp-1",
  dataset_id: "ds-1",
  split_id: "sp-1",
  name: "Regression Tuning",
  problem_type: "regression",
  method: "random_search",
  status: "completed",
  primary_metric: "rmse",
  direction: "minimize",
  best_trial_id: "t-2",
  best_score: 0.28,
  ranking: {
    primary_metric: "rmse",
    direction: "minimize",
    baseline_score: 1.05,
    best_beats_baseline: true,
    selection_bias_note: "Held-out test set remains untouched.",
    significance_note: "Small CV differences may not be statistically significant.",
    model_comparison: [
      {
        model_id: "ridge",
        display_name: "Ridge Regression",
        default_score: 0.4,
        optimized_score: 0.28,
        improvement_over_default: 0.12,
        baseline_score: 1.05,
        best_trial_number: 2,
      },
    ],
    history: [
      {
        trial_number: 1,
        model_id: "ridge",
        display_name: "Ridge Regression",
        status: "completed",
        score: 0.4,
        best_so_far: 0.4,
        is_baseline: false,
      },
      {
        trial_number: 2,
        model_id: "ridge",
        display_name: "Ridge Regression",
        status: "completed",
        score: 0.28,
        best_so_far: 0.28,
        is_baseline: false,
      },
    ],
    duration_by_model: [
      {
        model_id: "ridge",
        display_name: "Ridge Regression",
        trial_count: 2,
        mean_duration_seconds: 0.15,
        total_duration_seconds: 0.3,
      },
    ],
    parameter_importance: {
      ridge: { available: false, reason: "Requires at least 6 completed trials." },
    },
  },
  trials: [
    {
      id: "t-1",
      trial_number: 1,
      model_id: "ridge",
      display_name: "Ridge Regression",
      is_baseline: false,
      is_default_reference: true,
      status: "completed",
      primary_metric_value: 0.4,
      primary_metric_std: 0.03,
      rank: 2,
      eligible_for_ranking: true,
      total_folds: 3,
      successful_folds: 3,
      failed_folds: 0,
      hyperparameters: { alpha: 1.0 },
      effective_hyperparameters: { alpha: 1.0 },
      total_duration_seconds: 0.14,
      aggregated_metrics: { mae: { mean: 0.31 }, r2: { mean: 0.81 } },
      fold_results: [{ fold_index: 0, status: "completed", train_rows: 40, val_rows: 20, metrics: { rmse: 0.4 }, fit_duration_seconds: 0.05 }],
    },
    {
      id: "t-2",
      trial_number: 2,
      model_id: "ridge",
      display_name: "Ridge Regression",
      is_baseline: false,
      is_default_reference: false,
      status: "completed",
      primary_metric_value: 0.28,
      primary_metric_std: 0.02,
      rank: 1,
      eligible_for_ranking: true,
      total_folds: 3,
      successful_folds: 3,
      failed_folds: 0,
      hyperparameters: { alpha: 0.1 },
      effective_hyperparameters: { alpha: 0.1 },
      total_duration_seconds: 0.16,
      aggregated_metrics: { mae: { mean: 0.21 }, r2: { mean: 0.91 } },
      fold_results: [{ fold_index: 0, status: "completed", train_rows: 40, val_rows: 20, metrics: { rmse: 0.28 }, fit_duration_seconds: 0.05 }],
    },
  ],
  artifacts: [
    {
      id: "art-1",
      model_id: "ridge",
      refit_partitions_used: ["train"],
      refit_row_count: 80,
      held_out_test_row_count: 20,
      sha256_checksum: "abcdef0123456789abcdef0123456789",
      size_bytes: 2048,
    },
  ],
};

describe("OptimizationResultsPanel", () => {
  it("renders governance banners, default vs optimized comparison, leaderboard, and triggers refit", async () => {
    const refitOptimizationTrial = vi.fn().mockResolvedValue({
      id: "art-2",
      refit_row_count: 80,
      held_out_test_row_count: 20,
    });
    const onRefresh = vi.fn().mockResolvedValue();

    render(
      <OptimizationResultsPanel
        runDetail={{ run_config: { method: "random_search" } }}
        resultsData={MOCK_RESULTS}
        api={{ refitOptimizationTrial }}
        onRefresh={onRefresh}
      />
    );

    expect(screen.getByText(/Held-out test set remains untouched/i)).toBeInTheDocument();
    expect(screen.getByText(/Default vs\. Optimized vs\. Baseline Comparison/i)).toBeInTheDocument();
    expect(screen.getByText(/Trial Leaderboard \(2 trials\)/i)).toBeInTheDocument();
    expect(screen.getByText(/abcdef012345/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Refit & Save Best Pipeline/i }));
    await waitFor(() => {
      expect(refitOptimizationTrial).toHaveBeenCalledWith("opt-run-99", "t-2", false);
      expect(onRefresh).toHaveBeenCalledTimes(1);
    });
  });
});
