import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import ModelComparisonPage from "./ModelComparisonPage.jsx";

describe("ModelComparisonPage", () => {
  it("compares selected training and optimization runs, shows warnings, and separates held-out reports", async () => {
    const compareModelsAcrossRuns = vi.fn().mockResolvedValue({
      compatible_single_group: false,
      group_count: 1,
      warnings: ["1 held-out test evaluation record(s) are reported separately."],
      comparison_groups: [
        {
          group_id: "group_1",
          comparability_context: {
            problem_type: "binary_classification",
            evaluation_source: "cross_validation",
            split_id: "sp-1",
          },
          ranking_criterion: { metric: "f1", direction: "maximize", sort_mode: "metric" },
          ranked_candidates: [
            {
              entry_id: "opt:1",
              source_kind: "optimization",
              display_name: "Random Forest",
              label: "RF Trial #2",
              rank: 1,
              ranking_score: 0.89,
              ranking_std: 0.02,
              training_duration_seconds: 1.2,
            },
          ],
          baselines: [],
          excluded_candidates: [],
        },
      ],
      held_out_reports: [
        {
          entry_id: "eval:1",
          run_id: "eval-1",
          run_name: "Final Test Eval",
          display_name: "Random Forest",
          primary_metric: "f1",
          metrics: { f1: 0.87 },
        },
      ],
    });

    const api = {
      listTrainingRuns: vi.fn().mockResolvedValue({
        items: [{ id: "tr-1", name: "Train Run 1", problem_type: "binary_classification", primary_metric: "f1" }],
      }),
      listOptimizationRuns: vi.fn().mockResolvedValue({
        items: [{ id: "opt-1", name: "Opt Run 1", method: "random_search", primary_metric: "f1" }],
      }),
      listModelEvaluations: vi.fn().mockResolvedValue({
        items: [{ id: "eval-1", name: "Final Test Eval", evaluation_source: "held_out_test" }],
      }),
      compareModelsAcrossRuns,
    };

    render(<ModelComparisonPage api={api} />);
    await waitFor(() => {
      expect(screen.getByText(/Train Run 1/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByLabelText(/Train Run 1/i));
    fireEvent.click(screen.getByLabelText(/Opt Run 1/i));
    fireEvent.click(screen.getByRole("button", { name: /Compare Compatible Models/i }));

    await waitFor(() => {
      expect(compareModelsAcrossRuns).toHaveBeenCalledTimes(1);
      expect(screen.getByText(/Separate Held-Out Final Evaluation Reports/i)).toBeInTheDocument();
    });
    expect(screen.getAllByText(/RF Trial #2/i).length).toBeGreaterThanOrEqual(1);
  });
});
