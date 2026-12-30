const FALLBACK_CV_STRATEGIES = [
  {
    id: "kfold",
    label: "K-Fold",
    supported_problem_types: ["binary_classification", "multiclass_classification", "regression"],
    supports_repeats: false,
    supports_gap: false,
    description: "Splits training data into K folds of approximately equal size.",
  },
  {
    id: "stratified_kfold",
    label: "Stratified K-Fold",
    supported_problem_types: ["binary_classification", "multiclass_classification"],
    supports_repeats: false,
    supports_gap: false,
    description: "Preserves target class proportions in every training/validation fold.",
  },
  {
    id: "repeated_kfold",
    label: "Repeated K-Fold",
    supported_problem_types: ["binary_classification", "multiclass_classification", "regression"],
    supports_repeats: true,
    supports_gap: false,
    description: "Repeats K-Fold across multiple random shuffles.",
  },
  {
    id: "repeated_stratified_kfold",
    label: "Repeated Stratified K-Fold",
    supported_problem_types: ["binary_classification", "multiclass_classification"],
    supports_repeats: true,
    supports_gap: false,
    description: "Repeats Stratified K-Fold across multiple random shuffles.",
  },
  {
    id: "group_kfold",
    label: "Group K-Fold",
    supported_problem_types: ["binary_classification", "multiclass_classification", "regression"],
    supports_repeats: false,
    supports_gap: false,
    description: "Keeps all observations from the same group strictly within one fold.",
  },
  {
    id: "stratified_group_kfold",
    label: "Stratified Group K-Fold",
    supported_problem_types: ["binary_classification", "multiclass_classification"],
    supports_repeats: false,
    supports_gap: false,
    description: "Combines group isolation with class-proportion stratification.",
  },
  {
    id: "time_series_split",
    label: "Time Series Split",
    supported_problem_types: ["binary_classification", "multiclass_classification", "regression"],
    supports_repeats: false,
    supports_gap: true,
    description: "Expanding chronological window folds without lookahead leakage.",
  },
];

function CrossValidationStepPanel({ config, updateConfig, catalogs = {}, uiMode = "beginner" }) {
  const cv = config.cross_validation;
  const strategies = catalogs.cv?.strategies?.length
    ? catalogs.cv.strategies
    : FALLBACK_CV_STRATEGIES;
  const activeSpec = strategies.find((s) => s.id === cv.strategy) || strategies[0];

  const patchCv = (updates) => {
    updateConfig((prev) => ({
      ...prev,
      cross_validation: { ...prev.cross_validation, ...updates },
    }));
  };

  return (
    <div className="stack">
      <h2>Step 7: Cross-Validation Configuration</h2>
      <p className="muted">
        Configure how candidate models will be validated inside the training partition during future
        model selection.
      </p>

      <div className="prep-column-checks">
        <label className="prep-col-chip">
          <input
            type="checkbox"
            checked={Boolean(cv.enabled)}
            onChange={(e) => patchCv({ enabled: e.target.checked })}
          />
          Enable Cross-Validation on Training Partition
        </label>
      </div>

      {cv.enabled ? (
        <>
          <div className="eda-controls">
            <div className="eda-control-group">
              <label htmlFor="cv-strategy-select">Cross-Validation Strategy</label>
              <select
                id="cv-strategy-select"
                value={cv.strategy}
                onChange={(e) => {
                  const nextId = e.target.value;
                  const nextSpec = strategies.find((s) => s.id === nextId);
                  patchCv({
                    strategy: nextId,
                    n_repeats: nextSpec?.supports_repeats ? Math.max(2, cv.n_repeats || 2) : 1,
                    gap: nextSpec?.supports_gap ? cv.gap || 0 : 0,
                  });
                }}
              >
                {strategies.map((st) => {
                  const compatible = (st.supported_problem_types || []).includes(
                    config.problem_type
                  );
                  return (
                    <option key={st.id} value={st.id} disabled={!compatible}>
                      {st.label}
                      {!compatible ? " (Incompatible with current problem type)" : ""}
                    </option>
                  );
                })}
              </select>
            </div>

            <div className="eda-control-group">
              <label htmlFor="cv-splits-input">Number of Folds (2–20)</label>
              <input
                id="cv-splits-input"
                type="number"
                min="2"
                max="20"
                value={cv.n_splits}
                onChange={(e) =>
                  patchCv({ n_splits: Math.min(20, Math.max(2, Number(e.target.value) || 2)) })
                }
              />
            </div>

            {activeSpec?.supports_repeats && (
              <div className="eda-control-group">
                <label htmlFor="cv-repeats-input">Repeats (2–10)</label>
                <input
                  id="cv-repeats-input"
                  type="number"
                  min="2"
                  max="10"
                  value={cv.n_repeats || 2}
                  onChange={(e) =>
                    patchCv({ n_repeats: Math.min(10, Math.max(2, Number(e.target.value) || 2)) })
                  }
                />
              </div>
            )}

            {activeSpec?.supports_gap && (
              <div className="eda-control-group">
                <label htmlFor="cv-gap-input">Temporal Fold Gap (rows)</label>
                <input
                  id="cv-gap-input"
                  type="number"
                  min="0"
                  max="10000"
                  value={cv.gap ?? 0}
                  onChange={(e) => patchCv({ gap: Math.max(0, Number(e.target.value) || 0) })}
                />
              </div>
            )}

            {uiMode === "advanced" && cv.strategy !== "time_series_split" && (
              <div className="eda-control-group">
                <label htmlFor="cv-random-state">CV Random Seed</label>
                <input
                  id="cv-random-state"
                  type="number"
                  min="0"
                  max="2147483647"
                  value={cv.random_state ?? 42}
                  onChange={(e) => patchCv({ random_state: Number(e.target.value) || 0 })}
                />
              </div>
            )}
          </div>

          {uiMode === "advanced" &&
            (cv.strategy === "kfold" || cv.strategy === "stratified_kfold") && (
              <div className="prep-column-checks">
                <label className="prep-col-chip">
                  <input
                    type="checkbox"
                    checked={Boolean(cv.shuffle)}
                    onChange={(e) => patchCv({ shuffle: e.target.checked })}
                  />
                  Shuffle training rows before assigning CV folds
                </label>
              </div>
            )}

          {activeSpec && (
            <div className="eda-note-box">
              <strong>{activeSpec.label}:</strong> {activeSpec.description}
            </div>
          )}
        </>
      ) : (
        <div className="eda-warning-box">
          Cross-validation is disabled. Make sure you use a 3-way (Train / Validation / Test) split
          so model selection does not leak into the held-out test set.
        </div>
      )}

      <p className="muted" role="note">
        {catalogs.cv?.note ||
          "Cross-validation runs strictly inside the training partition; the held-out test set never participates in CV."}
      </p>
    </div>
  );
}

export default CrossValidationStepPanel;
