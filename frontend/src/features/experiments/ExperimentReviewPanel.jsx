const SECTION_TO_STEP = {
  dataset: 0,
  target: 1,
  problem: 2,
  features: 3,
  preprocessing: 4,
  split: 5,
  cross_validation: 6,
  metrics: 7,
  imbalance: 7,
  resources: 8,
};

function ExperimentReviewPanel({
  config,
  datasetId = "",
  datasets = [],
  prepConfigs = [],
  effectiveSelected = [],
  splitManifest = null,
  validationResult = null,
  snapshots = [],
  busyAction = "",
  onJumpToStep,
  onValidate,
  onSaveDraft,
  onCreateSnapshot,
}) {
  const dataset = datasets.find((d) => d.id === datasetId);
  const prepConfig = prepConfigs.find((p) => p.id === config.preprocessing_config_id);

  const tiles = [
    {
      title: "Dataset & Name",
      step: 0,
      body: `${config.name} · ${dataset ? dataset.display_name : datasetId || "Not selected"}`,
    },
    {
      title: "Target Column",
      step: 1,
      body: config.target_column
        ? `${config.target_column} (missing policy: ${config.missing_target_policy})`
        : "Not selected",
    },
    {
      title: "Problem Type",
      step: 2,
      body: (config.problem_type || "").replaceAll("_", " "),
    },
    {
      title: "Input Features",
      step: 3,
      body: `${effectiveSelected.length} selected (target excluded)`,
    },
    {
      title: "Preprocessing",
      step: 4,
      body: prepConfig
        ? `${prepConfig.name} (v${prepConfig.version})`
        : config.preprocessing_config_id
          ? `Config ${config.preprocessing_config_id}`
          : "None (use dataset as-is)",
    },
    {
      title: "Data Splitting",
      step: 5,
      body: splitManifest
        ? `${splitManifest.strategy} (${splitManifest.mode}) — Train ${splitManifest.train_count} / Val ${splitManifest.validation_count} / Test ${splitManifest.test_count}`
        : `${config.split.strategy} (${config.split.mode}) — Train ${Math.round(config.split.train_size * 100)}% / Val ${Math.round(config.split.validation_size * 100)}% / Test ${Math.round(config.split.test_size * 100)}% (not yet generated)`,
    },
    {
      title: "Cross-Validation",
      step: 6,
      body: config.cross_validation.enabled
        ? `${config.cross_validation.strategy} · ${config.cross_validation.n_splits} folds${
            config.cross_validation.n_repeats > 1
              ? ` × ${config.cross_validation.n_repeats} repeats`
              : ""
          }`
        : "Disabled",
    },
    {
      title: "Metrics & Imbalance",
      step: 7,
      body: `Primary: ${config.metrics.primary_metric}${
        config.metrics.additional_metrics?.length
          ? ` (+${config.metrics.additional_metrics.length} additional)`
          : ""
      } · Imbalance: ${config.imbalance.strategy}`,
    },
    {
      title: "Training Resources",
      step: 8,
      body: `${config.resources.profile} · ${config.resources.max_training_duration_seconds}s · ${config.resources.max_cpu_workers} CPU · up to ${config.resources.max_candidate_models} models`,
    },
  ];

  return (
    <div className="stack">
      <h2>Step 10: Review &amp; Training Readiness</h2>
      <p className="muted">
        Review every configuration choice, run full leakage-safe readiness validation, and freeze an
        immutable configuration snapshot before future model training.
      </p>

      <div className="exp-review-grid">
        {tiles.map((tile) => (
          <div key={tile.title} className="exp-review-tile">
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: "0.5rem",
                marginBottom: "0.35rem",
              }}
            >
              <strong>{tile.title}</strong>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => onJumpToStep?.(tile.step)}
                aria-label={`Edit ${tile.title}`}
              >
                Edit
              </button>
            </div>
            <p className="muted" style={{ margin: 0 }}>
              {tile.body}
            </p>
          </div>
        ))}
      </div>

      <div className="prep-step-actions">
        <button
          type="button"
          className="btn btn-primary btn-sm"
          disabled={busyAction === "validate"}
          onClick={onValidate}
        >
          {busyAction === "validate" ? "Validating…" : "Validate Training Readiness"}
        </button>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          disabled={busyAction === "save"}
          onClick={onSaveDraft}
        >
          {busyAction === "save" ? "Saving…" : "Save Experiment"}
        </button>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          disabled={busyAction === "snapshot"}
          onClick={onCreateSnapshot}
        >
          {busyAction === "snapshot" ? "Snapshotting…" : "Create Immutable Snapshot"}
        </button>
      </div>

      {validationResult && (
        <div className="stack" aria-live="polite">
          {validationResult.ready_for_training ? (
            <div className="eda-note-box" role="status">
              <span className="status-pill exp-status-ready">Ready for Training</span>{" "}
              <strong>Experiment ready for model training.</strong>
              <p style={{ marginTop: "0.4rem", marginBottom: 0 }}>
                {validationResult.readiness_note ||
                  "Configuration passed all structural, statistical, and leakage-boundary checks. Actual model training will become available in Milestone 6."}
              </p>
            </div>
          ) : (
            <div className="alert-error" role="alert">
              <strong>Not Ready for Training</strong> — Resolve the blocking issues below:
              <ul style={{ marginTop: "0.4rem", marginBottom: 0 }}>
                {(validationResult.errors || []).map((err, idx) => {
                  const targetStep = SECTION_TO_STEP[err.section];
                  return (
                    <li key={`${err.code || idx}-${idx}`} style={{ marginBottom: "0.3rem" }}>
                      <strong>[{err.section}]</strong> {err.message}{" "}
                      {targetStep !== undefined && (
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => onJumpToStep?.(targetStep)}
                        >
                          Go to {err.section}
                        </button>
                      )}
                    </li>
                  );
                })}
              </ul>
            </div>
          )}

          {(validationResult.warnings || []).length > 0 && (
            <div className="stack">
              <strong>Advisories &amp; Warnings ({validationResult.warnings.length})</strong>
              {validationResult.warnings.map((w, idx) => (
                <div key={`${w.code || idx}-${idx}`} className="eda-warning-box">
                  <strong>[{w.section}]</strong> {w.message}
                </div>
              ))}
            </div>
          )}

          {(validationResult.info || []).length > 0 && (
            <div className="eda-note-box">
              <strong>Validation Notes</strong>
              <ul style={{ marginBottom: 0 }}>
                {validationResult.info.map((line, idx) => (
                  <li key={idx}>{line}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      <div className="stack">
        <h3>Immutable Configuration Snapshots ({snapshots.length})</h3>
        <p className="muted">
          Snapshots freeze the exact experiment settings, dataset checksum, split reference, and
          preprocessing steps so later edits cannot alter recorded configurations.
        </p>
        {snapshots.length === 0 ? (
          <p className="muted">No immutable snapshots created yet.</p>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Snapshot ID</th>
                  <th scope="col">Version</th>
                  <th scope="col">Split ID</th>
                  <th scope="col">SHA-256</th>
                  <th scope="col">Created</th>
                </tr>
              </thead>
              <tbody>
                {snapshots.map((snap) => (
                  <tr key={snap.id}>
                    <td>
                      <code>{snap.id}</code>
                    </td>
                    <td>v{snap.experiment_version}</td>
                    <td>{snap.split_id || "—"}</td>
                    <td>
                      <code>{snap.snapshot_sha256.slice(0, 16)}…</code>
                    </td>
                    <td>{new Date(snap.created_at).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

export default ExperimentReviewPanel;
