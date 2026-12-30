const FALLBACK_PROFILES = [
  {
    id: "fast",
    label: "Fast (Quick Iteration)",
    description: "Short training duration target and compact candidate set.",
    defaults: {
      profile: "fast",
      max_training_duration_seconds: 120,
      max_cpu_workers: 2,
      memory_budget_mb: 1024,
      max_candidate_models: 3,
      deterministic_mode: true,
    },
  },
  {
    id: "balanced",
    label: "Balanced (Recommended Default)",
    description: "Evaluates the standard candidate suite with moderate local CPU and time budgets.",
    defaults: {
      profile: "balanced",
      max_training_duration_seconds: 300,
      max_cpu_workers: 2,
      memory_budget_mb: 2048,
      max_candidate_models: 5,
      deterministic_mode: true,
    },
  },
  {
    id: "thorough",
    label: "Thorough (Extended Local Search)",
    description: "Allows broader candidate evaluation and longer local duration targets.",
    defaults: {
      profile: "thorough",
      max_training_duration_seconds: 900,
      max_cpu_workers: 4,
      memory_budget_mb: 4096,
      max_candidate_models: 10,
      deterministic_mode: true,
    },
  },
];

function ResourcesStepPanel({ config, updateConfig, catalogs = {}, uiMode = "beginner" }) {
  const res = config.resources;
  const profiles = catalogs.resources?.profiles?.length
    ? catalogs.resources.profiles
    : FALLBACK_PROFILES;

  const patchResources = (updates) => {
    updateConfig((prev) => ({
      ...prev,
      resources: { ...prev.resources, ...updates },
    }));
  };

  const handleProfileChange = (nextProfile) => {
    const found = profiles.find((p) => p.id === nextProfile);
    if (found?.defaults) {
      patchResources({ ...found.defaults });
    } else {
      patchResources({ profile: nextProfile });
    }
  };

  const activeProfileSpec = profiles.find((p) => p.id === res.profile);

  return (
    <div className="stack">
      <h2>Step 9: Local Training Resource Profile</h2>
      <p className="muted">
        Configure local execution budgets that will guide future training runs in Milestone 6.
      </p>

      <div className="eda-controls">
        <div className="eda-control-group">
          <label htmlFor="res-profile-select">Resource Profile</label>
          <select
            id="res-profile-select"
            value={res.profile}
            onChange={(e) => handleProfileChange(e.target.value)}
          >
            {profiles.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
            <option value="custom">Custom Budgets</option>
          </select>
        </div>
      </div>

      {activeProfileSpec && (
        <div className="eda-note-box">
          <strong>{activeProfileSpec.label}:</strong> {activeProfileSpec.description}
        </div>
      )}

      {(uiMode === "advanced" || res.profile === "custom") ? (
        <>
          <div className="eda-controls">
            <div className="eda-control-group">
              <label htmlFor="res-duration-input">Max Duration Target (seconds, 10–7200)</label>
              <input
                id="res-duration-input"
                type="number"
                min="10"
                max="7200"
                value={res.max_training_duration_seconds}
                onChange={(e) =>
                  patchResources({
                    profile: "custom",
                    max_training_duration_seconds: Math.min(
                      7200,
                      Math.max(10, Number(e.target.value) || 60)
                    ),
                  })
                }
              />
            </div>

            <div className="eda-control-group">
              <label htmlFor="res-workers-input">Max CPU Workers (1–16)</label>
              <input
                id="res-workers-input"
                type="number"
                min="1"
                max="16"
                value={res.max_cpu_workers}
                onChange={(e) =>
                  patchResources({
                    profile: "custom",
                    max_cpu_workers: Math.min(16, Math.max(1, Number(e.target.value) || 1)),
                  })
                }
              />
            </div>

            <div className="eda-control-group">
              <label htmlFor="res-memory-input">Memory Budget Guideline (MB, 256–32768)</label>
              <input
                id="res-memory-input"
                type="number"
                min="256"
                max="32768"
                value={res.memory_budget_mb}
                onChange={(e) =>
                  patchResources({
                    profile: "custom",
                    memory_budget_mb: Math.min(32768, Math.max(256, Number(e.target.value) || 512)),
                  })
                }
              />
            </div>

            <div className="eda-control-group">
              <label htmlFor="res-candidates-input">Max Candidate Models (1–25)</label>
              <input
                id="res-candidates-input"
                type="number"
                min="1"
                max="25"
                value={res.max_candidate_models}
                onChange={(e) =>
                  patchResources({
                    profile: "custom",
                    max_candidate_models: Math.min(25, Math.max(1, Number(e.target.value) || 1)),
                  })
                }
              />
            </div>
          </div>

          <div className="prep-column-checks">
            <label className="prep-col-chip">
              <input
                type="checkbox"
                checked={Boolean(res.deterministic_mode)}
                onChange={(e) => patchResources({ deterministic_mode: e.target.checked })}
              />
              Prefer deterministic execution (propagate fixed random seeds where supported)
            </label>
          </div>
        </>
      ) : (
        <div className="exp-review-grid">
          <div className="exp-review-tile">
            <strong>Duration Target:</strong> {res.max_training_duration_seconds}s
          </div>
          <div className="exp-review-tile">
            <strong>CPU Workers:</strong> {res.max_cpu_workers}
          </div>
          <div className="exp-review-tile">
            <strong>Memory Budget:</strong> {res.memory_budget_mb} MB
          </div>
          <div className="exp-review-tile">
            <strong>Candidate Models:</strong> up to {res.max_candidate_models}
          </div>
        </div>
      )}

      <div className="eda-warning-box" role="note">
        {catalogs.resources?.disclaimer ||
          "Duration targets and memory budgets are local execution guidelines for future training workers, not guaranteed wall-clock runtimes or OS-level hard memory limits."}
      </div>
    </div>
  );
}

export default ResourcesStepPanel;
