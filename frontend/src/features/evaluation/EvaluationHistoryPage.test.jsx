import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import EvaluationHistoryPage from "./EvaluationHistoryPage.jsx";

describe("EvaluationHistoryPage", () => {
  it("lists persisted immutable evaluations and filters by evaluation source", async () => {
    const listModelEvaluations = vi.fn().mockResolvedValue({
      items: [
        {
          id: "eval-1",
          experiment_id: "exp-1",
          experiment_name: "Churn Exp",
          dataset_id: "ds-1",
          dataset_name: "churn.csv",
          display_name: "Logistic Regression",
          name: "Held-Out Final v1",
          problem_type: "binary_classification",
          evaluation_source: "held_out_test",
          primary_metric: "f1",
          primary_metric_value: 0.87,
          status: "completed",
          is_immutable: true,
          evaluation_config_version: "1.0",
        },
      ],
      pagination: { total: 1, limit: 15, offset: 0, has_more: false },
    });

    render(<EvaluationHistoryPage api={{ listModelEvaluations }} />);
    await waitFor(() => {
      expect(screen.getByText("Held-Out Final v1")).toBeInTheDocument();
    });
    expect(screen.getByText("Immutable")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Evaluation Source"), {
      target: { value: "held_out_test" },
    });
    await waitFor(() => {
      expect(listModelEvaluations).toHaveBeenLastCalledWith(
        expect.objectContaining({ evaluationSource: "held_out_test" })
      );
    });
  });
});
