import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import DatasetVersionsPanel from "./DatasetVersionsPanel.jsx";

afterEach(cleanup);

describe("DatasetVersionsPanel", () => {
  it("lists versions, compares two versions, and inspects dependencies", async () => {
    const api = {
      listDatasetVersions: vi.fn().mockResolvedValue({
        versions: [
          {
            id: "v2",
            version_number: 2,
            display_name: "Iris v2",
            row_count: 160,
            column_count: 5,
            sha256_checksum: "222222222222",
            status: "active",
            description: "Added 10 rows",
          },
          {
            id: "v1",
            version_number: 1,
            display_name: "Iris v1",
            row_count: 150,
            column_count: 5,
            sha256_checksum: "111111111111",
            status: "active",
            description: "Initial",
          },
        ],
      }),
      uploadDatasetVersion: vi.fn(),
      compareDatasetVersions: vi.fn().mockResolvedValue({
        compatibility: "compatible_schema",
        deltas: { row_count_delta: 10, column_count_delta: 0 },
        schema_changes: { added_columns: [], removed_columns: [] },
        methodology_disclosure: "Row-by-row diffs are not computed.",
      }),
      restoreDatasetVersion: vi.fn().mockResolvedValue({ version_number: 1 }),
      inspectDatasetVersionDependencies: vi.fn().mockResolvedValue({
        entity_id: "v2",
        active_jobs: [],
        active_model_versions: [{ model_version_id: "mv-1" }],
        experiments: [],
        immutable_evaluations: [],
        can_safely_delete: false,
        blocking_reasons: ["1 non-archived registered model version depends on this entity."],
      }),
      deleteDatasetVersion: vi.fn(),
    };

    render(<DatasetVersionsPanel datasetId="ds-1" api={api} />);

    expect(await screen.findByText("Iris v2")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Compare Versions" }));
    expect(await screen.findByText("compatible_schema")).toBeTruthy();

    fireEvent.click(screen.getAllByRole("button", { name: "Dependencies" })[0]);
    await waitFor(() =>
      expect(screen.getByText(/Deletion blocked by active references/i)).toBeTruthy()
    );
  });
});
