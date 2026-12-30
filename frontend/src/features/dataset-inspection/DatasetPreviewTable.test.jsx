import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import DatasetPreviewTable from "./DatasetPreviewTable.jsx";

const DATASET_ID = "11111111-1111-4111-8111-111111111111";
const LONG_TEXT =
  "This is a deliberately long plain-text description exceeding sixty characters to verify truncation.";

describe("DatasetPreviewTable", () => {
  it("renders missing values, truncates/expands long text, escapes untrusted HTML, and paginates", async () => {
    const fetchDatasetPreview = vi
      .fn()
      .mockResolvedValueOnce({
        dataset_id: DATASET_ID,
        columns: ["note", "score"],
        column_dtypes: { note: "str", score: "float64" },
        rows: [
          { note: "<script>alert(1)</script>", score: null },
          { note: LONG_TEXT, score: 42.5 },
        ],
        total_rows: 3,
        preview_rows: 2,
        offset: 0,
        page: 1,
        page_size: 10,
        total_pages: 2,
        has_previous: false,
        has_next: true,
      })
      .mockResolvedValueOnce({
        dataset_id: DATASET_ID,
        columns: ["note", "score"],
        column_dtypes: { note: "str", score: "float64" },
        rows: [{ note: "Row three", score: 19 }],
        total_rows: 3,
        preview_rows: 1,
        offset: 10,
        page: 2,
        page_size: 10,
        total_pages: 2,
        has_previous: true,
        has_next: false,
      });

    const { container } = render(
      <DatasetPreviewTable datasetId={DATASET_ID} api={{ fetchDatasetPreview }} />
    );

    await waitFor(() => {
      expect(screen.getByText("Missing")).toBeInTheDocument();
    });

    // Untrusted HTML rendered safely as literal text, never injected as a <script> tag.
    expect(screen.getByText("<script>alert(1)</script>")).toBeInTheDocument();
    expect(container.querySelector("script")).toBeNull();

    // Long text truncated with expand/collapse toggle
    expect(screen.queryByText(LONG_TEXT)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "More" }));
    expect(screen.getByText(LONG_TEXT)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Less" }));
    expect(screen.queryByText(LONG_TEXT)).not.toBeInTheDocument();

    // Paginate to page 2
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    await waitFor(() => {
      expect(screen.getByText("Row three")).toBeInTheDocument();
    });
    expect(fetchDatasetPreview).toHaveBeenLastCalledWith(
      DATASET_ID,
      expect.objectContaining({ page: 2, pageSize: 10 })
    );
  });

  it("changes page size back to page 1 and handles error + retry", async () => {
    const fetchDatasetPreview = vi
      .fn()
      .mockRejectedValueOnce(new Error("Preview failed"))
      .mockResolvedValueOnce({
        dataset_id: DATASET_ID,
        columns: ["a"],
        column_dtypes: { a: "int64" },
        rows: [{ a: 1 }],
        total_rows: 1,
        preview_rows: 1,
        offset: 0,
        page: 1,
        page_size: 10,
        total_pages: 1,
        has_previous: false,
        has_next: false,
      })
      .mockResolvedValueOnce({
        dataset_id: DATASET_ID,
        columns: ["a"],
        column_dtypes: { a: "int64" },
        rows: [{ a: 1 }],
        total_rows: 1,
        preview_rows: 1,
        offset: 0,
        page: 1,
        page_size: 25,
        total_pages: 1,
        has_previous: false,
        has_next: false,
      });

    render(<DatasetPreviewTable datasetId={DATASET_ID} api={{ fetchDatasetPreview }} />);

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Preview failed/i);
    });

    fireEvent.click(screen.getByRole("button", { name: /Retry/i }));
    await waitFor(() => {
      expect(screen.getByText("Page 1 of 1 · Showing 1–1 of 1 rows")).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/Rows per page/i), {
      target: { value: "25" },
    });
    await waitFor(() => {
      expect(fetchDatasetPreview).toHaveBeenLastCalledWith(
        DATASET_ID,
        expect.objectContaining({ page: 1, pageSize: 25 })
      );
    });
  });
});
