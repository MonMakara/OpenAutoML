import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import LineageGraphPanel from "./LineageGraphPanel.jsx";

afterEach(cleanup);

describe("LineageGraphPanel", () => {
  it("renders accessible SVG DAG, switches to table fallback, and reports missing refs", async () => {
    const api = {
      getExperimentLineage: vi.fn().mockResolvedValue({
        nodes: [
          {
            node_id: "dataset:ds-1",
            entity_type: "dataset",
            entity_id: "ds-1",
            label: "Churn CSV",
            status: "ready",
            stage_order: 0,
            route: "#/datasets/ds-1",
            metadata: { rows: 100 },
          },
          {
            node_id: "experiment:exp-1",
            entity_type: "experiment",
            entity_id: "exp-1",
            label: "Churn Exp",
            status: "ready_for_training",
            stage_order: 3,
            route: "#/experiments/exp-1/hub",
            metadata: {},
          },
        ],
        edges: [
          {
            source: "dataset:ds-1",
            target: "experiment:exp-1",
            relation: "uses_dataset",
          },
        ],
        missing_references: [
          { entity_type: "training_artifact", entity_id: "art-9", reason: "deleted" },
        ],
        truncated: false,
      }),
      getModelVersionLineage: vi.fn(),
    };

    render(<LineageGraphPanel mode="experiment" entityId="exp-1" api={api} />);

    expect(
      await screen.findByRole("img", { name: /Provenance lineage directed acyclic graph/i })
    ).toBeTruthy();
    expect(screen.getByText(/Missing \/ Broken References Detected/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Switch to Table View" }));
    expect(screen.getByRole("table")).toBeTruthy();
  });
});
