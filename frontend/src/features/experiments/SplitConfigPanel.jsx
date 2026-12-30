import BarHistogramChart from "../eda/charts/BarHistogramChart.jsx";

function roundProp(v) {
  return Math.round(v * 1000) / 1000;
}

function SplitConfigPanel({
  config,
  updateConfig,
  columns = [],
  catalogs = {},
  uiMode = "beginner",
  splitManifest = null,
  busyAction = "",
  onGenerateSplit,
}) {
  const split = config.split;
  const isRegression = config.problem_type === "regression";
  const strategies = catalogs.splitting?.strategies || [
    { id: "random", label: "Random Split", description: "Uniform random row assignment." },
    {
      id: "stratified",
      label: "Stratified Split",
      description: "Preserves class proportions across partitions (classification only).",
    },
    {
      id: "group",
      label: "Group-Aware Split",
      description: "Keeps all rows sharing a group ID in a single partition.",
    },
    {
      id: "chronological",
      label: "Chronological Split",
      description: "Orders rows by timestamp so test rows strictly follow training rows.",
    },
  ];

  const patchSplit = (updater) => {
    updateConfig((prev) => ({
      ...prev,
      split: typeof updater === "function" ? updater(prev.split) : { ...prev.split, ...updater },
    }));
  };

  const handleModeChange = (nextMode) => {
    if (nextMode === "train_test") {
      patchSplit({
        mode: "train_test",
        train_size: 0.8,
        validation_size: 0.0,
        test_size: 0.2,
      });
    } else {
      patchSplit({
        mode: "train_validation_test",
        train_size: 0.7,
        validation_size: 0.15,
        test_size: 0.15,
      });
    }
  };

  const handleTestPctChange = (rawPct) => {
    const testSize = Math.min(0.5, Math.max(0.05, Number(rawPct) / 100));
    if (split.mode === "train_test") {
      patchSplit({
        test_size: roundProp(testSize),
        validation_size: 0.0,
        train_size: roundProp(1 - testSize),
      });
    } else {
      const valSize = Math.min(split.validation_size || 0.15, roundProp(0.9 - testSize));
      const trainSize = roundProp(1 - testSize - valSize);
      if (trainSize >= 0.1) {
        patchSplit({
          test_size: roundProp(testSize),
          validation_size: roundProp(valSize),
          train_size: trainSize,
        });
      }
    }
  };

  const handleValPctChange = (rawPct) => {
    const valSize = Math.min(0.4, Math.max(0.05, Number(rawPct) / 100));
    const testSize = Math.min(split.test_size || 0.15, roundProp(0.9 - valSize));
    const trainSize = roundProp(1 - valSize - testSize);
    if (trainSize >= 0.1) {
      patchSplit({
        validation_size: roundProp(valSize),
        test_size: roundProp(testSize),
        train_size: trainSize,
      });
    }
  };

  const trainPct = Math.round((split.train_size || 0) * 100);
  const valPct = Math.round((split.validation_size || 0) * 100);
  const testPct = Math.round((split.test_size || 0) * 100);

  const quality = splitManifest?.quality || null;
  const partitions = quality?.partitions || null;
  const assignedTotal = splitManifest
    ? (splitManifest.train_count || 0) +
      (splitManifest.validation_count || 0) +
      (splitManifest.test_count || 0)
    : 0;

  // Build grouped class distribution chart data for classification manifests.
  let classChart = null;
  if (!isRegression && partitions) {
    const partKeys = ["train", "validation", "test"].filter((k) => Boolean(partitions[k]));
    const classSet = new Set();
    partKeys.forEach((k) => {
      Object.keys(partitions[k]?.target_summary?.class_percentages || {}).forEach((cls) =>
        classSet.add(cls)
      );
    });
    const classes = Array.from(classSet).sort();
    if (classes.length > 0 && partKeys.length > 0) {
      classChart = {
        categories: classes,
        series: partKeys.map((k) => ({
          name: k.charAt(0).toUpperCase() + k.slice(1),
          values: classes.map(
            (cls) => partitions[k]?.target_summary?.class_percentages?.[cls] ?? 0
          ),
        })),
      };
    }
  }

  return (
    <div className="stack">
      <h2>Step 6: Data Splitting &amp; Partition Verification</h2>
      <p className="muted">
        Define how eligible dataset rows are partitioned into non-overlapping training, optional
        validation, and held-out test sets.
      </p>

      <div className="eda-controls">
        <div className="eda-control-group">
          <label htmlFor="split-mode-select">Split Mode</label>
          <select
            id="split-mode-select"
            value={split.mode}
            onChange={(e) => handleModeChange(e.target.value)}
          >
            <option value="train_test">2-Way Split (Train / Test)</option>
            <option value="train_validation_test">3-Way Split (Train / Validation / Test)</option>
          </select>
        </div>

        <div className="eda-control-group">
          <label htmlFor="split-strategy-select">Splitting Strategy</label>
          <select
            id="split-strategy-select"
            value={split.strategy}
            onChange={(e) => patchSplit({ strategy: e.target.value })}
          >
            {strategies.map((st) => {
              const disabled = isRegression && st.id === "stratified";
              return (
                <option key={st.id} value={st.id} disabled={disabled}>
                  {st.label}
                  {disabled ? " (Classification only)" : ""}
                </option>
              );
            })}
          </select>
        </div>

        <div className="eda-control-group">
          <label htmlFor="split-test-pct">Test Proportion ({testPct}%)</label>
          <input
            id="split-test-pct"
            type="range"
            min="5"
            max="50"
            step="1"
            value={testPct}
            onChange={(e) => handleTestPctChange(e.target.value)}
          />
        </div>

        {split.mode === "train_validation_test" && (
          <div className="eda-control-group">
            <label htmlFor="split-val-pct">Validation Proportion ({valPct}%)</label>
            <input
              id="split-val-pct"
              type="range"
              min="5"
              max="40"
              step="1"
              value={valPct}
              onChange={(e) => handleValPctChange(e.target.value)}
            />
          </div>
        )}

        {split.strategy !== "chronological" && (
          <div className="eda-control-group">
            <label htmlFor="split-random-state">Random Seed</label>
            <input
              id="split-random-state"
              type="number"
              min="0"
              max="2147483647"
              value={split.random_state ?? 42}
              onChange={(e) => patchSplit({ random_state: Number(e.target.value) || 0 })}
            />
          </div>
        )}

        {split.strategy === "group" && (
          <div className="eda-control-group">
            <label htmlFor="split-group-column">Group Identifier Column</label>
            <select
              id="split-group-column"
              value={split.group_column || ""}
              onChange={(e) => patchSplit({ group_column: e.target.value || null })}
            >
              <option value="">Choose group column…</option>
              {columns
                .filter((c) => c.name !== config.target_column)
                .map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name} ({c.detected_type})
                  </option>
                ))}
            </select>
          </div>
        )}

        {split.strategy === "chronological" && (
          <>
            <div className="eda-control-group">
              <label htmlFor="split-time-column">Timestamp / Order Column</label>
              <select
                id="split-time-column"
                value={split.time_column || ""}
                onChange={(e) => patchSplit({ time_column: e.target.value || null })}
              >
                <option value="">Choose time column…</option>
                {columns
                  .filter((c) => c.name !== config.target_column)
                  .map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name} ({c.detected_type})
                    </option>
                  ))}
              </select>
            </div>
            <div className="eda-control-group">
              <label htmlFor="split-temporal-gap">Temporal Gap Rows</label>
              <input
                id="split-temporal-gap"
                type="number"
                min="0"
                max="10000"
                value={split.temporal_gap ?? 0}
                onChange={(e) => patchSplit({ temporal_gap: Math.max(0, Number(e.target.value) || 0) })}
              />
            </div>
          </>
        )}
      </div>

      {uiMode === "advanced" && (
        <div className="prep-column-checks">
          {(split.strategy === "random" || split.strategy === "stratified") && (
            <label className="prep-col-chip">
              <input
                type="checkbox"
                checked={Boolean(split.shuffle)}
                onChange={(e) => patchSplit({ shuffle: e.target.checked })}
              />
              Shuffle rows before splitting
            </label>
          )}
          {(split.strategy === "group" || split.strategy === "chronological") && (
            <label className="prep-col-chip">
              <input
                type="checkbox"
                checked={Boolean(split.include_split_columns_as_features)}
                onChange={(e) =>
                  patchSplit({ include_split_columns_as_features: e.target.checked })
                }
              />
              Include group/time split column as model input feature (use with caution)
            </label>
          )}
        </div>
      )}

      <div>
        <div className="eda-chart-header">
          <h3 className="eda-chart-title">Proposed Partition Proportions (Configuration)</h3>
          <p className="eda-chart-subtitle">
            Target split: Train {trainPct}%
            {split.mode === "train_validation_test" ? ` · Validation ${valPct}%` : ""} · Test{" "}
            {testPct}%
          </p>
        </div>
        <div
          className="exp-split-bar"
          role="img"
          aria-label={`Proposed split proportions: Train ${trainPct}%, ${
            split.mode === "train_validation_test" ? `Validation ${valPct}%, ` : ""
          }Test ${testPct}%`}
        >
          <div className="exp-split-seg exp-split-train" style={{ width: `${trainPct}%` }}>
            Train {trainPct}%
          </div>
          {split.mode === "train_validation_test" && valPct > 0 && (
            <div className="exp-split-seg exp-split-val" style={{ width: `${valPct}%` }}>
              Val {valPct}%
            </div>
          )}
          <div className="exp-split-seg exp-split-test" style={{ width: `${testPct}%` }}>
            Test {testPct}%
          </div>
        </div>
      </div>

      <div className="prep-step-actions">
        <button
          type="button"
          className="btn btn-primary btn-sm"
          disabled={busyAction === "split" || !config.target_column}
          onClick={onGenerateSplit}
        >
          {busyAction === "split"
            ? "Generating Split Manifest…"
            : "Generate Reproducible Split Manifest"}
        </button>
      </div>

      {splitManifest && (
        <div className="stack">
          <div className="eda-note-box">
            <strong>Generated Reproducible Split Manifest</strong>{" "}
            <span className="format-pill">ID: {splitManifest.split_id}</span>{" "}
            <span
              className={`status-pill ${
                splitManifest.checksum_matches_dataset ? "exp-status-ready" : "exp-status-invalid"
              }`}
            >
              {splitManifest.checksum_matches_dataset
                ? "Dataset Checksum Verified"
                : "Dataset Changed Since Split"}
            </span>
            <p className="muted" style={{ marginTop: "0.35rem" }}>
              Manifest SHA-256: <code>{splitManifest.manifest_sha256.slice(0, 16)}…</code> ·
              Assigned: {assignedTotal} rows · Excluded: {splitManifest.excluded_count} rows
            </p>
          </div>

          {assignedTotal > 0 && (
            <div
              className="exp-split-bar"
              role="img"
              aria-label={`Generated split row counts: Train ${splitManifest.train_count}, Validation ${splitManifest.validation_count}, Test ${splitManifest.test_count}`}
            >
              <div
                className="exp-split-seg exp-split-train"
                style={{ width: `${(splitManifest.train_count / assignedTotal) * 100}%` }}
              >
                Train ({splitManifest.train_count})
              </div>
              {splitManifest.validation_count > 0 && (
                <div
                  className="exp-split-seg exp-split-val"
                  style={{ width: `${(splitManifest.validation_count / assignedTotal) * 100}%` }}
                >
                  Val ({splitManifest.validation_count})
                </div>
              )}
              <div
                className="exp-split-seg exp-split-test"
                style={{ width: `${(splitManifest.test_count / assignedTotal) * 100}%` }}
              >
                Test ({splitManifest.test_count})
              </div>
            </div>
          )}

          {classChart && (
            <BarHistogramChart
              title="Class Distribution Across Generated Partitions (%)"
              subtitle="Verify class coverage across Train, Validation, and Test splits."
              xLabel="Target Class"
              yLabel="Percentage (%)"
              mode="grouped"
              categories={classChart.categories}
              series={classChart.series}
            />
          )}

          {isRegression && partitions && (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Partition</th>
                    <th scope="col">Rows</th>
                    <th scope="col">Share (%)</th>
                    <th scope="col">Target Min</th>
                    <th scope="col">Target Median</th>
                    <th scope="col">Target Mean</th>
                    <th scope="col">Target Std</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(partitions).map(([name, info]) => (
                    <tr key={name}>
                      <td>{name}</td>
                      <td>{info.row_count}</td>
                      <td>{info.percentage_of_assigned}%</td>
                      <td>{info.target_summary?.min ?? "—"}</td>
                      <td>{info.target_summary?.median ?? "—"}</td>
                      <td>{info.target_summary?.mean ?? "—"}</td>
                      <td>{info.target_summary?.std ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {quality?.group_diagnostics && (
            <div className="eda-note-box">
              <strong>Group Isolation Diagnostics ({quality.group_diagnostics.group_column}):</strong>{" "}
              <span
                className={`status-pill ${
                  quality.group_diagnostics.zero_group_overlap_verified
                    ? "exp-status-ready"
                    : "exp-status-invalid"
                }`}
              >
                {quality.group_diagnostics.zero_group_overlap_verified
                  ? "Zero Group Overlap Verified"
                  : "Group Overlap Detected"}
              </span>
              <p className="muted" style={{ marginTop: "0.35rem" }}>
                Unique groups per partition:{" "}
                {Object.entries(quality.group_diagnostics.groups_per_partition || {})
                  .map(([p, c]) => `${p}: ${c}`)
                  .join(" · ")}
              </p>
            </div>
          )}

          {quality?.chronological_diagnostics && (
            <div className="eda-note-box">
              <strong>
                Chronological Split Diagnostics ({quality.chronological_diagnostics.time_column}):
              </strong>{" "}
              <span
                className={`status-pill ${
                  quality.chronological_diagnostics.chronological_order_verified
                    ? "exp-status-ready"
                    : "exp-status-invalid"
                }`}
              >
                {quality.chronological_diagnostics.chronological_order_verified
                  ? "Chronological Order Verified"
                  : "Order Violation Detected"}
              </span>
              <p className="muted" style={{ marginTop: "0.35rem" }}>
                Temporal gap rows excluded:{" "}
                {quality.chronological_diagnostics.temporal_gap_rows_excluded}
              </p>
              <ul>
                {Object.entries(quality.chronological_diagnostics.date_ranges || {}).map(
                  ([p, range]) => (
                    <li key={p}>
                      <strong>{p}:</strong> {range.start || "—"} → {range.end || "—"}
                    </li>
                  )
                )}
              </ul>
            </div>
          )}

          {(quality?.warnings || []).map((w, idx) => (
            <div key={idx} className="eda-warning-box">
              {w}
            </div>
          ))}

          {quality?.governance_note && (
            <p className="muted" role="note">
              {quality.governance_note}
            </p>
          )}
        </div>
      )}
    </div>
  );
}

export default SplitConfigPanel;
