import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import ExperimentLifecyclePage from "./ExperimentLifecyclePage.jsx";

afterEach(cleanup);

function makeMockApi() {
  return {
    getExperimentOverview: vi.fn().mockResolvedValue({
      id: "exp-1",
      dataset_id: "ds-1",
      dataset_version_id: "dv-1",
      name: "Churn Lifecycle Exp",
      target_column: "churn",
      problem_type: "binary_classification",
      status: "ready_for_training",
      is_pinned: false,
      is_archived: false,
      counts: {
        training_runs: 2,
        optimization_runs: 1,
        evaluations: 3,
        explainability_runs: 1,
        registered_model_versions: 1,
        reproduction_runs: 1,
      },
    }),
    getExperimentTimeline: vi.fn().mockResolvedValue({
      items: [
        {
          event_type: "training_run_completed",
          actor_type: "system",
          summary: "Training run completed",
          timestamp: "2026-12-30T12:00:00Z",
        },
      ],
    }),
    listExperimentConfigVersions: vi.fn().mockResolvedValue({
      versions: [
        {
          id: "cv-2",
          config_type: "experiment",
          version_number: 2,
          config_checksum: "bbbbbbbbbbbb",
          description: "Updated CV folds",
          created_at: "2026-12-30T12:00:00Z",
        },
        {
          id: "cv-1",
          config_type: "experiment",
          version_number: 1,
          config_checksum: "aaaaaaaaaaaa",
          description: "Initial",
          created_at: "2026-12-29T12:00:00Z",
        },
      ],
    }),
    compareConfigVersions: vi.fn().mockResolvedValue({
      total_changes: 1,
      changes: [{ path: "cv.n_splits", category: "cross_validation", before: 5, after: 10 }],
    }),
    listDatasetVersions: vi.fn().mockResolvedValue({
      versions: [
        { id: "dv-1", version_number: 1, display_name: "Churn v1", row_count: 100, status: "active" },
      ],
    }),
    bindExperimentDatasetVersion: vi.fn().mockResolvedValue({}),
    archiveExperiment: vi.fn().mockResolvedValue({
      id: "exp-1",
      dataset_id: "ds-1",
      name: "Churn Lifecycle Exp",
      target_column: "churn",
      problem_type: "binary_classification",
      status: "ready_for_training",
      is_pinned: false,
      is_archived: true,
      counts: {},
    }),
    restoreExperiment: vi.fn().mockResolvedValue({}),
    updateExperimentMetadata: vi.fn().mockResolvedValue({
      id: "exp-1",
      dataset_id: "ds-1",
      name: "Churn Lifecycle Exp",
      target_column: "churn",
      problem_type: "binary_classification",
      status: "ready_for_training",
      is_pinned: true,
      is_archived: false,
      counts: {},
    }),
    listEntityTags: vi.fn().mockResolvedValue({ tags: ["baseline"] }),
    addEntityTag: vi.fn().mockResolvedValue({ tags: ["baseline", "v2"] }),
    removeEntityTag: vi.fn().mockResolvedValue({ tags: [] }),
    listEntityNotes: vi.fn().mockResolvedValue({ notes: [] }),
    createEntityNote: vi.fn().mockResolvedValue({
      id: "note-1",
      title: "Observation",
      category: "observation",
      content: "Balanced classes",
      created_at: "2026-12-30T12:05:00Z",
    }),
    deleteEntityNote: vi.fn().mockResolvedValue({ deleted: true }),
  };
}

describe("ExperimentLifecyclePage", () => {
  it("renders overview, switches tabs, diffs versions, and manages tags/notes", async () => {
    const api = makeMockApi();
    render(<ExperimentLifecyclePage experimentId="exp-1" api={api} />);

    expect(await screen.findByText("Churn Lifecycle Exp")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Pin" }));
    await waitFor(() => expect(api.updateExperimentMetadata).toHaveBeenCalledWith("exp-1", { is_pinned: true }));

    fireEvent.click(screen.getByRole("tab", { name: "Activity Timeline" }));
    expect(await screen.findByText("Training run completed")).toBeTruthy();

    fireEvent.click(screen.getByRole("tab", { name: "Config Versions" }));
    fireEvent.click(screen.getByRole("button", { name: "Compare Versions" }));
    expect(await screen.findByText(/1 change\(s\) detected/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("tab", { name: "Tags & Notes" }));
    fireEvent.change(screen.getByLabelText("Add Tag"), { target: { value: "v2" } });
    fireEvent.click(screen.getByRole("button", { name: "Add Tag" }));
    await waitFor(() => expect(api.addEntityTag).toHaveBeenCalledWith("experiment", "exp-1", "v2"));
  });
});
