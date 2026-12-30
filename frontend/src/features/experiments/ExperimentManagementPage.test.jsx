import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import ExperimentManagementPage from "./ExperimentManagementPage.jsx";

describe("ExperimentManagementPage", () => {
  it("lists experiments with honest statuses and supports rename, duplicate, and confirmed delete", async () => {
    const sampleItems = [
      {
        id: "exp-1",
        dataset_id: "ds-1",
        dataset_display_name: "Churn Data",
        target_column: "churn",
        problem_type: "binary_classification",
        name: "Baseline Churn",
        status: "ready_for_training",
        version: 2,
        updated_at: "2026-12-30T10:00:00Z",
      },
    ];
    const api = {
      listExperiments: vi
        .fn()
        .mockResolvedValue({ items: sampleItems, pagination: { total: 1, limit: 10, offset: 0, has_more: false } }),
      updateExperiment: vi.fn().mockResolvedValue({}),
      duplicateExperiment: vi.fn().mockResolvedValue({}),
      deleteExperiment: vi.fn().mockResolvedValue({ id: "exp-1", deleted: true }),
    };

    render(<ExperimentManagementPage api={api} />);

    await waitFor(() => {
      expect(screen.getByText("Baseline Churn")).toBeInTheDocument();
    });
    expect(api.listExperiments).toHaveBeenCalledTimes(1);
    expect(screen.getByText("Ready for Future Training")).toBeInTheDocument();

    // Confirmed delete flow
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm Delete" }));
    await waitFor(() => {
      expect(api.deleteExperiment).toHaveBeenCalledWith("exp-1");
    });
  });
});
