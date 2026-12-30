import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import ClassificationResultsPanel from "./ClassificationResultsPanel.jsx";

describe("ClassificationResultsPanel", () => {
  it("renders ranked validation results, fold chart, baseline comparison, and refit action", async () => {
    const api = {
      refitTrainingCandidate: vi.fn().mockResolvedValue({
        id: "art-1",
        refit_partitions_used: ["train"],
        refit_row_count: 80,
        held_out_test_row_count: 20,
      }),
    };
    const onRefreshResults = vi.fn().mockResolvedValue(undefined);

    const resultsData = {
      id: "run-1",
      primary_metric: "f1",
      evaluation_source: "cross_validation",
      selected_candidate_id: null,
      comparison: {
        top_eligible_label: "Random Forest Classifier",
        top_model_beats_baseline: true,
        governance_note:
          "Candidate rankings reflect cross-validation performance only; held-out test data is never used.",
      },
      candidates: [
        {
          id: "c1",
          model_id: "dummy_classifier",
          label: "Baseline (most_frequent)",
          is_baseline: true,
          status: "completed",
          rank: 2,
          primary_metric_value: 0.4,
          primary_metric_std: 0.01,
          total_folds: 3,
          successful_folds: 3,
          total_duration_seconds: 0.02,
          aggregated_metrics: { f1: { mean: 0.4 }, accuracy: { mean: 0.5 } },
          fold_results: [],
        },
        {
          id: "c2",
          model_id: "random_forest_classifier",
          label: "Random Forest Classifier",
          is_baseline: false,
          status: "completed",
          rank: 1,
          primary_metric_value: 0.89,
          primary_metric_std: 0.02,
          total_folds: 3,
          successful_folds: 3,
          total_duration_seconds: 0.45,
          aggregated_metrics: {
            f1: { mean: 0.89 },
            accuracy: { mean: 0.9 },
            roc_auc: { mean: 0.94 },
          },
          fold_results: [
            { fold_index: 0, status: "completed", val_rows: 20, metrics: { values: { f1: 0.88 } } },
            { fold_index: 1, status: "completed", val_rows: 20, metrics: { values: { f1: 0.9 } } },
          ],
          applied_adjustments: ["Applied training-only median imputation."],
          warnings: [],
        },
      ],
      artifacts: [],
    };

    render(
      <ClassificationResultsPanel
        resultsData={resultsData}
        api={api}
        onRefreshResults={onRefreshResults}
      />
    );

    expect(screen.getAllByText(/Cross-Validation Score/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/outperformed baseline/i)).toBeInTheDocument();
    expect(screen.getByText(/Cross-Validation Fold Scores/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Refit & Save/i }));
    await waitFor(() => {
      expect(api.refitTrainingCandidate).toHaveBeenCalledWith("run-1", "c2", false);
    });
    expect(screen.getByText(/Artifact ID: art-1/i)).toBeInTheDocument();
  });
});
