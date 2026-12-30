import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import RegressionResultsPanel from "./RegressionResultsPanel.jsx";

describe("RegressionResultsPanel", () => {
  it("renders regression metrics, preserves negative R2 visibly, and supports refit", async () => {
    const resultsData = {
      id: "run-reg-1",
      experiment_id: "exp-reg-1",
      dataset_id: "ds-1",
      split_id: "sp-1",
      name: "Housing Price Run",
      problem_type: "regression",
      status: "completed",
      primary_metric: "rmse",
      evaluation_source: "cross_validation",
      comparison: {
        direction: "minimize",
        top_eligible_label: "Ridge Regression",
        top_model_beats_baseline: true,
        governance_note: "Validation CV only; held-out test stays excluded.",
      },
      warnings: [],
      selected_candidate_id: null,
      candidates: [
        {
          id: "c-ridge",
          model_id: "ridge_regressor",
          label: "Ridge Regression",
          is_baseline: false,
          status: "completed",
          rank: 1,
          primary_metric_name: "rmse",
          primary_metric_value: 2.345,
          primary_metric_std: 0.12,
          total_folds: 3,
          successful_folds: 3,
          total_duration_seconds: 0.18,
          target_transform_method: "log1p",
          target_metadata: { target_column: "price", min: 10, median: 50, max: 120, std: 25 },
          aggregated_metrics: {
            rmse: { mean: 2.345 },
            mae: { mean: 1.81 },
            mse: { mean: 5.499 },
            r2: { mean: 0.912 },
            median_ae: { mean: 1.5 },
            mape: { mean: 0.042 },
            smape: { mean: 0.041 },
          },
          fold_results: [
            { fold_index: 0, status: "completed", val_rows: 20, metrics: { values: { rmse: 2.2 } } },
            { fold_index: 1, status: "completed", val_rows: 20, metrics: { values: { rmse: 2.4 } } },
            { fold_index: 2, status: "completed", val_rows: 20, metrics: { values: { rmse: 2.435 } } },
          ],
          applied_adjustments: ["Wrapped regressor with log1p target transform."],
          warnings: [],
        },
        {
          id: "c-bad",
          model_id: "decision_tree_regressor",
          label: "Overfit Tree",
          is_baseline: false,
          status: "completed",
          rank: 3,
          primary_metric_name: "rmse",
          primary_metric_value: 14.2,
          primary_metric_std: 1.1,
          total_folds: 3,
          successful_folds: 3,
          total_duration_seconds: 0.09,
          aggregated_metrics: {
            rmse: { mean: 14.2 },
            mae: { mean: 11.4 },
            mse: { mean: 201.64 },
            r2: { mean: -0.245 },
            median_ae: { mean: 9.8 },
            mape: { mean: 0.31 },
            smape: { mean: 0.28 },
          },
          fold_results: [],
          applied_adjustments: [],
          warnings: [],
        },
        {
          id: "c-base",
          model_id: "dummy_regressor",
          label: "Baseline (mean)",
          is_baseline: true,
          status: "completed",
          rank: 2,
          primary_metric_name: "rmse",
          primary_metric_value: 12.1,
          primary_metric_std: 0.4,
          total_folds: 3,
          successful_folds: 3,
          total_duration_seconds: 0.01,
          aggregated_metrics: {
            rmse: { mean: 12.1 },
            mae: { mean: 9.9 },
            mse: { mean: 146.41 },
            r2: { mean: -0.01 },
          },
          fold_results: [],
          applied_adjustments: [],
          warnings: [],
        },
      ],
      artifacts: [],
    };

    const api = {
      refitTrainingCandidate: vi.fn().mockResolvedValue({
        id: "art-reg-1",
        refit_partitions_used: ["train"],
        refit_row_count: 60,
        held_out_test_row_count: 20,
      }),
    };
    const onRefresh = vi.fn().mockResolvedValue();

    render(
      <RegressionResultsPanel
        resultsData={resultsData}
        api={api}
        onRefreshResults={onRefresh}
      />
    );

    expect(screen.getByText(/Regression Validation Comparison/i)).toBeInTheDocument();
    expect(screen.getAllByText(/lower is better/i).length).toBeGreaterThan(0);
    // Negative R2 must remain visibly preserved and never labeled as "% accuracy"
    expect(screen.getByText("-0.2450")).toBeInTheDocument();
    expect(screen.queryByText(/% accuracy/i)).not.toBeInTheDocument();
    expect(screen.getByText(/Target Transformation:/i)).toBeInTheDocument();

    // Trigger Refit & Save on top regressor
    const refitButtons = screen.getAllByRole("button", { name: /Refit & Save/i });
    fireEvent.click(refitButtons[0]);

    await waitFor(() => {
      expect(api.refitTrainingCandidate).toHaveBeenCalledWith("run-reg-1", "c-ridge", false);
    });
    expect(screen.getByText(/Artifact ID: art-reg-1/i)).toBeInTheDocument();
    expect(onRefresh).toHaveBeenCalledTimes(1);
  });
});
