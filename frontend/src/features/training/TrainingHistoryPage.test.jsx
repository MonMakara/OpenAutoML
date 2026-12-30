import { render, screen, waitFor } from "@testing-library/react";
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
});
