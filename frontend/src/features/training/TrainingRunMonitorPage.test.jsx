import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import TrainingRunMonitorPage from "./TrainingRunMonitorPage.jsx";

describe("TrainingRunMonitorPage", () => {
  it("displays genuine active stage/fold measurements, supports safe cancel, and stops polling on terminal status", async () => {
    const runningDetail = {
      id: "run-1",
      experiment_id: "exp-1",
      experiment_name: "Churn Exp",
      dataset_id: "ds-1",
      dataset_display_name: "churn.csv",
      name: "Live Classification Run",
      problem_type: "binary_classification",
      primary_metric: "f1",
      status: "running",
      current_stage: "training_candidates",
      current_model_label: "Logistic Regression",
      current_fold: 2,
      total_folds: 5,
      total_candidates: 2,
      completed_candidates: 1,
      failed_candidates: 0,
      cancel_requested: false,
      duration_seconds: null,
      warnings: [],
      candidates: [
        {
          id: "c1",
          label: "Baseline (most_frequent)",
          is_baseline: true,
          status: "completed",
          total_folds: 5,
          successful_folds: 5,
          primary_metric_value: 0.45,
          total_duration_seconds: 0.05,
        },
        {
          id: "c2",
          label: "Logistic Regression",
          is_baseline: false,
          status: "running",
          total_folds: 5,
          successful_folds: 2,
          primary_metric_value: null,
          total_duration_seconds: 0.12,
        },
      ],
    };

    const api = {
      fetchTrainingRun: vi.fn().mockResolvedValue(runningDetail),
      fetchTrainingRunStatus: vi.fn().mockResolvedValue({
        ...runningDetail,
        status: "completed",
        current_stage: "completed",
        completed_candidates: 2,
        elapsed_seconds: 1.42,
      }),
      fetchTrainingRunResults: vi.fn().mockResolvedValue({
        id: "run-1",
        evaluation_source: "cross_validation",
        candidates: runningDetail.candidates,
        artifacts: [],
      }),
      cancelTrainingRun: vi.fn().mockResolvedValue({
        id: "run-1",
        status: "cancelling",
        cancel_requested: true,
      }),
    };

    render(<TrainingRunMonitorPage runId="run-1" api={api} pollIntervalMs={50} />);

    await waitFor(() => {
      expect(screen.getByText("Live Classification Run")).toBeInTheDocument();
    });
    expect(screen.getByText("2 / 5")).toBeInTheDocument();

    // Cancel button triggers safe cancelling transition
    fireEvent.click(screen.getByRole("button", { name: /Cancel Training/i }));
    await waitFor(() => {
      expect(api.cancelTrainingRun).toHaveBeenCalledWith("run-1");
    });

    // Polling observes terminal completion and fetches results
    await waitFor(() => {
      expect(api.fetchTrainingRunResults).toHaveBeenCalledTimes(1);
    });
  });
});
