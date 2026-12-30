import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import SplitConfigPanel from "./SplitConfigPanel.jsx";

function makeBaseConfig(overrides = {}) {
  return {
    problem_type: "binary_classification",
    target_column: "label",
    split: {
      mode: "train_test",
      strategy: "stratified",
      train_size: 0.8,
      validation_size: 0.0,
      test_size: 0.2,
      shuffle: true,
      random_state: 42,
      group_column: null,
      time_column: null,
      temporal_gap: 0,
      include_split_columns_as_features: false,
      ...(overrides.split || {}),
    },
    ...overrides,
  };
}

describe("SplitConfigPanel", () => {
  it("renders proposed partition bar, switches to 3-way split, and triggers split generation", () => {
    let state = makeBaseConfig();
    const updateConfig = vi.fn((fn) => {
      state = fn(state);
    });
    const onGenerateSplit = vi.fn();

    render(
      <SplitConfigPanel
        config={state}
        updateConfig={updateConfig}
        columns={[
          { name: "x1", detected_type: "numerical" },
          { name: "patient_id", detected_type: "categorical" },
          { name: "label", detected_type: "categorical" },
        ]}
        onGenerateSplit={onGenerateSplit}
      />
    );

    expect(screen.getByText(/Proposed Partition Proportions/i)).toBeInTheDocument();
    expect(screen.getByText("Train 80%")).toBeInTheDocument();
    expect(screen.getByText("Test 20%")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/Split Mode/i), {
      target: { value: "train_validation_test" },
    });
    expect(state.split.mode).toBe("train_validation_test");
    expect(state.split.validation_size).toBe(0.15);

    fireEvent.click(screen.getByRole("button", { name: /Generate Reproducible Split Manifest/i }));
    expect(onGenerateSplit).toHaveBeenCalledTimes(1);
  });

  it("displays generated manifest diagnostics including class distribution, group isolation, and chronological order", () => {
    const manifest = {
      split_id: "spl_001",
      manifest_sha256: "abcdef0123456789abcdef0123456789",
      checksum_matches_dataset: true,
      train_count: 70,
      validation_count: 15,
      test_count: 15,
      excluded_count: 2,
      quality: {
        partitions: {
          train: {
            row_count: 70,
            percentage_of_assigned: 70,
            target_summary: { class_percentages: { "0": 60, "1": 40 } },
          },
          validation: {
            row_count: 15,
            percentage_of_assigned: 15,
            target_summary: { class_percentages: { "0": 60, "1": 40 } },
          },
          test: {
            row_count: 15,
            percentage_of_assigned: 15,
            target_summary: { class_percentages: { "0": 60, "1": 40 } },
          },
        },
        group_diagnostics: {
          group_column: "patient_id",
          groups_per_partition: { train: 14, validation: 3, test: 3 },
          zero_group_overlap_verified: true,
        },
        chronological_diagnostics: {
          time_column: "event_date",
          temporal_gap_rows_excluded: 2,
          chronological_order_verified: true,
          date_ranges: {
            train: { start: "2026-01-01", end: "2026-03-01" },
            test: { start: "2026-03-05", end: "2026-04-01" },
          },
        },
        warnings: ["Minority class count is small."],
        governance_note: "Held-out test statistics must never be used to tune decisions.",
      },
    };

    render(
      <SplitConfigPanel
        config={makeBaseConfig()}
        updateConfig={vi.fn()}
        splitManifest={manifest}
        onGenerateSplit={vi.fn()}
      />
    );

    expect(screen.getByText(/Generated Reproducible Split Manifest/i)).toBeInTheDocument();
    expect(screen.getByText(/Dataset Checksum Verified/i)).toBeInTheDocument();
    expect(
      screen.getByText(/Class Distribution Across Generated Partitions/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/Zero Group Overlap Verified/i)).toBeInTheDocument();
    expect(screen.getByText(/Chronological Order Verified/i)).toBeInTheDocument();
    expect(screen.getByText(/Minority class count is small/i)).toBeInTheDocument();
  });
});
