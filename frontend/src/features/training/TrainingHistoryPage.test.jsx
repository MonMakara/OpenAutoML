import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import TrainingHistoryPage from "./TrainingHistoryPage.jsx";

describe("TrainingHistoryPage", () => {
  it("lists persisted runs once and warns when runs use incompatible dataset splits", async () => {
    const api = {
      listTrainingRuns: vi.fn().mockResolvedValue({
        items: [
          {
            id: "run-1",
            experiment_id: "exp-1",
            experiment_name: "Churn Exp",
            dataset_id: "ds-1",
            dataset_display_name: "churn.csv",
            split_id: "spl-aaa-111",
            name: "Fast Run #1",
            problem_type: "binary_classification",
            primary_metric: "f1",
            status: "completed",
            total_candidates: 4,
            completed_candidates: 4,
            top_eligible_label: "Random Forest Classifier",
            top_eligible_score: 0.8842,
            duration_seconds: 1.85,
            started_at: "2026-12-30T11:00:00Z",
            created_at: "2026-12-30T11:00:00Z",
          },
          {
            id: "run-2",
            experiment_id: "exp-1",
            experiment_name: "Churn Exp",
            dataset_id: "ds-1",
            dataset_display_name: "churn.csv",
            split_id: "spl-bbb-222",
            name: "Balanced Run #2",
            problem_type: "binary_classification",
            primary_metric: "f1",
            status: "failed",
            total_candidates: 5,
            completed_candidates: 0,
            top_eligible_label: null,
            top_eligible_score: null,
            duration_seconds: 0.42,
            started_at: "2026-12-30T11:10:00Z",
            created_at: "2026-12-30T11:10:00Z",
          },
        ],
        pagination: { total: 2, limit: 15, offset: 0, has_more: false },
      }),
    };

    render(<TrainingHistoryPage api={api} />);

    await waitFor(() => {
      expect(screen.getByText("Fast Run #1")).toBeInTheDocument();
    });
    expect(api.listTrainingRuns).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/Balanced Run #2/i)).toBeInTheDocument();
    expect(screen.getByText(/different dataset split IDs/i)).toBeInTheDocument();
  });

  it("warns on mixed classification and regression runs and filters by problem type", async () => {
    const api = {
      listTrainingRuns: vi
        .fn()
        .mockResolvedValueOnce({
          items: [
            {
              id: "run-cls",
              experiment_id: "exp-1",
              experiment_name: "Churn Exp",
              dataset_id: "ds-1",
              dataset_display_name: "churn.csv",
              split_id: "spl-1",
              name: "Churn Cls Run",
              problem_type: "binary_classification",
              primary_metric: "f1",
              status: "completed",
              total_candidates: 2,
              completed_candidates: 2,
              top_eligible_label: "Logistic Regression",
              top_eligible_score: 0.85,
              duration_seconds: 0.6,
              created_at: "2026-12-30T11:00:00Z",
            },
            {
              id: "run-reg",
              experiment_id: "exp-2",
              experiment_name: "Housing Exp",
              dataset_id: "ds-2",
              dataset_display_name: "housing.csv",
              split_id: "spl-2",
              name: "Housing Reg Run",
              problem_type: "regression",
              primary_metric: "rmse",
              status: "completed",
              total_candidates: 3,
              completed_candidates: 3,
              top_eligible_label: "Ridge Regression",
              top_eligible_score: 2.15,
              duration_seconds: 0.9,
              created_at: "2026-12-30T12:00:00Z",
            },
          ],
          pagination: { total: 2, limit: 15, offset: 0, has_more: false },
        })
        .mockResolvedValueOnce({
          items: [
            {
              id: "run-reg",
              experiment_id: "exp-2",
              experiment_name: "Housing Exp",
              dataset_id: "ds-2",
              dataset_display_name: "housing.csv",
              split_id: "spl-2",
              name: "Housing Reg Run",
              problem_type: "regression",
              primary_metric: "rmse",
              status: "completed",
              total_candidates: 3,
              completed_candidates: 3,
              top_eligible_label: "Ridge Regression",
              top_eligible_score: 2.15,
              duration_seconds: 0.9,
              created_at: "2026-12-30T12:00:00Z",
            },
          ],
          pagination: { total: 1, limit: 15, offset: 0, has_more: false },
        }),
    };

    render(<TrainingHistoryPage api={api} />);

    await waitFor(() => {
      expect(screen.getByText("Housing Reg Run")).toBeInTheDocument();
    });
    expect(screen.getByText(/span different problem types/i)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/Problem Type/i), {
      target: { value: "regression" },
    });

    await waitFor(() => {
      expect(api.listTrainingRuns).toHaveBeenCalledTimes(2);
    });
    expect(api.listTrainingRuns.mock.calls[1][0].problemType).toBe("regression");
    expect(screen.queryByText("Churn Cls Run")).not.toBeInTheDocument();
  });
});
