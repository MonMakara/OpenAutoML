const FALLBACK_METRICS = [
  {
    id: "accuracy",
    display_name: "Accuracy",
    description: "Fraction of total predictions that match the true class label.",
    supported_problem_types: ["binary_classification", "multiclass_classification"],
    direction: "maximize",
    prediction_type: "label",
    supports_averaging: false,
    limitations: "Can be misleadingly high on imbalanced datasets.",
  },
  {
    id: "f1",
    display_name: "F1-Score",
    description: "Harmonic mean of precision and recall.",
    supported_problem_types: ["binary_classification", "multiclass_classification"],
    direction: "maximize",
    prediction_type: "label",
    supports_averaging: true,
    allowed_averaging: ["binary", "macro", "micro", "weighted"],
    limitations: "Weights precision and recall equally.",
  },
  {
    id: "roc_auc",
    display_name: "ROC-AUC",
    description: "Area under the Receiver Operating Characteristic curve.",
    supported_problem_types: ["binary_classification", "multiclass_classification"],
    direction: "maximize",
    prediction_type: "probability",
    supports_averaging: false,
    limitations: "Can look optimistic under severe class imbalance.",
  },
  {
    id: "rmse",
    display_name: "RMSE (Root Mean Squared Error)",
    description: "Square root of average squared prediction errors.",
    supported_problem_types: ["regression"],
    direction: "minimize",
    prediction_type: "continuous",
    supports_averaging: false,
    limitations: "Sensitive to large outlier errors.",
  },
  {
    id: "mae",
    display_name: "MAE (Mean Absolute Error)",
    description: "Average absolute difference between predicted and actual values.",
    supported_problem_types: ["regression"],
    direction: "minimize",
    prediction_type: "continuous",
    supports_averaging: false,
    limitations: "Does not heavily penalize occasional large errors.",
  },
  {
    id: "r2",
    display_name: "R² (Coefficient of Determination)",
    description: "Proportion of target variance explained by predictions.",
    supported_problem_types: ["regression"],
    direction: "maximize",
    prediction_type: "continuous",
    supports_averaging: false,
    limitations: "Scale-free; pair with RMSE or MAE to inspect error magnitude.",
  },
];

const FALLBACK_IMBALANCE = [
  {
    id: "none",
    label: "No Imbalance Treatment",
    description: "Preserve natural class frequencies during training.",
    trade_offs: "Minority classes may receive lower recall when severe imbalance exists.",
  },
  {
    id: "class_weight",
    label: "Balanced Class Weighting",
    description: "Re-weight training loss inversely proportional to class frequencies.",
    trade_offs: "Supported only by compatible estimators; may shift probability calibration.",
  },
  {
    id: "random_oversampling",
    label: "Random Oversampling (Training Fold Only)",
    description: "Duplicates minority-class examples inside training folds only.",
    trade_offs: "Can risk overfitting repeated minority observations.",
  },
  {
    id: "random_undersampling",
    label: "Random Undersampling (Training Fold Only)",
    description: "Subsamples majority-class examples inside training folds only.",
    trade_offs: "Discards majority-class training information.",
  },
  {
    id: "smote",
    label: "SMOTE Synthetic Oversampling (Training Fold Only)",
    description: "Synthesizes interpolated minority examples in encoded numerical feature space.",
    trade_offs: "Requires encoded features and minority_count > k_neighbors.",
  },
];

function MetricsImbalanceStepPanel({
  config,
  updateConfig,
  catalogs = {},
  uiMode = "beginner",
}) {
  const isRegression = config.problem_type === "regression";
  const isMulticlass = config.problem_type === "multiclass_classification";

  const allMetrics = catalogs.metrics?.length ? catalogs.metrics : FALLBACK_METRICS;
  const compatibleMetrics = allMetrics.filter((m) =>
    (m.supported_problem_types || []).includes(config.problem_type)
  );
  const primarySpec =
    compatibleMetrics.find((m) => m.id === config.metrics.primary_metric) || compatibleMetrics[0];

  const imbalanceStrategies = catalogs.imbalance?.strategies?.length
    ? catalogs.imbalance.strategies
    : FALLBACK_IMBALANCE;
  const activeImbSpec =
    imbalanceStrategies.find((s) => s.id === config.imbalance.strategy) || imbalanceStrategies[0];

  const patchMetrics = (updates) => {
    updateConfig((prev) => ({
      ...prev,
      metrics: { ...prev.metrics, ...updates },
    }));
  };

  const patchImbalance = (updates) => {
    updateConfig((prev) => ({
      ...prev,
      imbalance: { ...prev.imbalance, ...updates },
    }));
  };

  const toggleAdditionalMetric = (metricId) => {
    const existing = config.metrics.additional_metrics || [];
    const next = existing.includes(metricId)
      ? existing.filter((x) => x !== metricId)
      : [...existing, metricId].slice(0, 10);
    patchMetrics({ additional_metrics: next });
  };

  const averagingOptions = isMulticlass
    ? ["macro", "weighted", "micro"]
    : ["binary", "macro", "weighted", "micro"];

  return (
    <div className="stack">
      <h2>Step 8: Evaluation Metrics &amp; Class Imbalance</h2>
      <p className="muted">
        Choose the primary metric used to compare candidate models during future training and
        optional additional reporting metrics.
      </p>

      <div className="eda-controls">
        <div className="eda-control-group">
          <label htmlFor="metrics-primary-select">Primary Evaluation Metric</label>
          <select
            id="metrics-primary-select"
            value={config.metrics.primary_metric}
            onChange={(e) => {
              const nextPrimary = e.target.value;
              patchMetrics({
                primary_metric: nextPrimary,
                additional_metrics: (config.metrics.additional_metrics || []).filter(
                  (m) => m !== nextPrimary
                ),
              });
            }}
          >
            {compatibleMetrics.map((m) => (
              <option key={m.id} value={m.id}>
                {m.display_name} ({m.direction === "minimize" ? "lower is better" : "higher is better"})
              </option>
            ))}
          </select>
        </div>

        {!isRegression && (
          <div className="eda-control-group">
            <label htmlFor="metrics-averaging-select">Classification Averaging</label>
            <select
              id="metrics-averaging-select"
              value={config.metrics.averaging || (isMulticlass ? "macro" : "binary")}
              onChange={(e) => patchMetrics({ averaging: e.target.value })}
            >
              {averagingOptions.map((opt) => (
                <option key={opt} value={opt}>
                  {opt}
                </option>
              ))}
            </select>
          </div>
        )}

        {!isRegression && !isMulticlass && uiMode === "advanced" && (
          <div className="eda-control-group">
            <label htmlFor="metrics-positive-label">Positive Class Label (optional)</label>
            <input
              id="metrics-positive-label"
              type="text"
              placeholder="e.g. 1 or yes"
              value={config.metrics.positive_label ?? ""}
              onChange={(e) => patchMetrics({ positive_label: e.target.value || null })}
            />
          </div>
        )}
      </div>

      {primarySpec && (
        <div className="eda-note-box">
          <strong>{primarySpec.display_name}:</strong> {primarySpec.description}{" "}
          <span className="format-pill">Optimize: {primarySpec.direction}</span>{" "}
          <span className="format-pill">Uses: {primarySpec.prediction_type}</span>
          {primarySpec.limitations && (
            <p className="muted" style={{ marginTop: "0.35rem" }}>
              Limitation: {primarySpec.limitations}
            </p>
          )}
          <p className="muted" style={{ marginTop: "0.35rem" }}>
            Note: Selecting an evaluation metric defines how models will be ranked in Milestone 6;
            changing the metric does not by itself improve model accuracy.
          </p>
        </div>
      )}

      <div>
        <strong>Additional Reporting Metrics</strong>
        <div className="prep-column-checks" role="group" aria-label="Additional metrics">
          {compatibleMetrics
            .filter((m) => m.id !== config.metrics.primary_metric)
            .map((m) => {
              const checked = (config.metrics.additional_metrics || []).includes(m.id);
              return (
                <label key={m.id} className="prep-col-chip">
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => toggleAdditionalMetric(m.id)}
                  />
                  {m.display_name}
                </label>
              );
            })}
        </div>
      </div>

      <hr style={{ border: "none", borderTop: "1px solid var(--border)" }} />

      <h3>Class Imbalance Strategy (Configuration Only)</h3>
      {isRegression ? (
        <div className="eda-note-box">
          Class imbalance strategies apply only to classification tasks and are automatically
          disabled for regression experiments.
        </div>
      ) : (
        <>
          <div className="eda-controls">
            <div className="eda-control-group">
              <label htmlFor="imbalance-strategy-select">Imbalance Handling Strategy</label>
              <select
                id="imbalance-strategy-select"
                value={config.imbalance.strategy}
                onChange={(e) => patchImbalance({ strategy: e.target.value })}
              >
                {imbalanceStrategies.map((st) => (
                  <option key={st.id} value={st.id}>
                    {st.label}
                  </option>
                ))}
              </select>
            </div>

            {config.imbalance.strategy === "smote" && (
              <div className="eda-control-group">
                <label htmlFor="imbalance-k-neighbors">SMOTE k_neighbors (1–20)</label>
                <input
                  id="imbalance-k-neighbors"
                  type="number"
                  min="1"
                  max="20"
                  value={config.imbalance.k_neighbors ?? 5}
                  onChange={(e) =>
                    patchImbalance({
                      k_neighbors: Math.min(20, Math.max(1, Number(e.target.value) || 5)),
                    })
                  }
                />
              </div>
            )}
          </div>

          {activeImbSpec && (
            <div className="eda-note-box">
              <strong>{activeImbSpec.label}:</strong> {activeImbSpec.description}
              {activeImbSpec.trade_offs && (
                <p className="muted" style={{ marginTop: "0.3rem" }}>
                  Trade-offs: {activeImbSpec.trade_offs}
                </p>
              )}
              <p className="muted" style={{ marginTop: "0.3rem" }}>
                Resampling is never applied to the full dataset or validation/test splits; during
                Milestone 6 training it runs strictly inside each training fold.
              </p>
            </div>
          )}
        </>
      )}
    </div>
  );
}

export default MetricsImbalanceStepPanel;
