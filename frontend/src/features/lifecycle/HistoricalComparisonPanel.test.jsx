import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import HistoricalComparisonPanel from "./HistoricalComparisonPanel.jsx";

afterEach(cleanup);

describe("HistoricalComparisonPanel", () => {
  it("disables numeric ranking when historical entries are incompatible", async () => {
    const api = {
      listRegisteredModels: vi.fn().mockResolvedValue({
        items: [
          {
            id: "rm-1",
            name: "Churn Model",
            latest_version: { id: "mv-1", version_number: 1, lifecycle_state: "validated" },
          },
        ],
      }),
      compareHistoricalEntries: vi.fn().mockResolvedValue({
        directly_comparable: false,
        ranking_allowed: false,
        incompatibility_reasons: ["Dataset checksums differ across compared entries."],
        entries: [
          {
            entry_type: "training_run",
            entry_id: "tr-1",
            label: "Run A",
            problem_type: "binary_classification",
            primary_metric: "accuracy",
            primary_metric_value: 0.91,
            dataset_checksum: "aaaaaaaaaa",
          },
          {
            entry_type: "model_version",
            entry_id: "mv-1",
            label: "Churn Model v1",
            problem_type: "binary_classification",
            primary_metric: "accuracy",
            primary_metric_value: 0.88,
            dataset_checksum: "bbbbbbbbbb",
          },
        ],
      }),
    };

    render(
      <HistoricalComparisonPanel
        trainingRuns={[{ id: "tr-1", name: "Run A", problem_type: "binary_classification" }]}
        optimizationRuns={[]}
        api={api}
      />
    );

    const trainCheckbox = await screen.findByLabelText(/\[Train\] Run A/i);
    const mvCheckbox = await screen.findByLabelText(/Churn Model v1/i);
    fireEvent.click(trainCheckbox);
    fireEvent.click(mvCheckbox);
    fireEvent.click(screen.getByRole("button", { name: /Compare Historical Entries \(2\)/i }));

    expect(
      await screen.findByText(/Descriptive Only \(Incompatible — Ranking Disabled\)/i)
    ).toBeTruthy();
    expect(screen.queryByRole("columnheader", { name: "Rank" })).toBeNull();
  });
});
