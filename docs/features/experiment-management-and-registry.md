# Milestone 12 — Experiment Management, Model Registry & Reproducibility (`AML-120`)

OpenAutoML Milestone 12 unifies the end-to-end machine learning lifecycle across datasets, preprocessing, experiments, training, hyperparameter optimization, evaluation, explainability, and background jobs—without introducing external MLOps infrastructure (no MLflow, Redis, Celery, cloud services, or mandatory dependencies).

See [ADR-015](../decisions/ADR-015-experiment-lifecycle-and-model-registry-architecture.md) for architectural decisions.

---

## 1. Core Capabilities

### 1.1 Experiment Lifecycle Management & Activity Timeline
- **Lifecycle Controls (`backend/app/lifecycle/experiment_lifecycle.py`):** Archive, restore, pin/unpin, rename, annotate, and search/filter/sort experiments (`include_archived`, `pinned_only`, `tag`, `problem_type`, `status`, `dataset_id`) while preserving immutable M5 `ExperimentSnapshot` records untouched.
- **Unified Activity Timeline (`backend/app/lifecycle/timeline.py`):** Chronologically aggregates user actions (`actor_type="user"`) and ML system events (`actor_type="system"`) across splits, snapshots, training runs, optimization runs, refits, model registry registrations, evaluations, XAI runs, and reproductions—without duplicating verbose worker logs.

### 1.2 Immutable Dataset Versioning & Schema Comparison
- **Immutable Versions (`backend/app/lifecycle/dataset_versions.py`):** Lazy `v1` backfill ensures seamless backward compatibility for pre-M12 datasets. Subsequent CSV/XLSX uploads create atomic `v2+` records storing SHA-256 checksums, schema fingerprints, row/column counts, and metadata via `LocalStorageService`.
- **Dataset Comparison (`backend/app/lifecycle/dataset_comparison.py`):** Compares two immutable versions across schema additions/removals, inferred type changes, missing-value & duplicate deltas, and numerical summary shifts, classifying compatibility (`identical_content`, `compatible_schema`, `potentially_incompatible`) with an explicit disclosure that tabular datasets do not guarantee stable row identity keys for row-by-row diffs.

### 1.3 Configuration Version Tracking & Categorized Diffing
- **Configuration Versioning (`backend/app/lifecycle/config_versions.py`):** Stores immutable snapshots across `preprocessing`, `experiment`, `training`, `optimization`, `evaluation`, and `explainability`, integrated with M5 `ExperimentSnapshot`, plus recursive categorized diffing (`compare_versions`).

### 1.4 Centralized Model Registry, Lifecycle States & Structured Model Cards
- **Model Registry (`backend/app/lifecycle/model_registry.py`):** Groups compatible fitted internal models (`RegisteredModel` -> zero-copy immutable `ModelVersion` referencing trusted `TrainingArtifact` / `OptimizationArtifact` records).
  - Enforces SHA-256 verification before registration and on demand (`verify_version_integrity`).
  - Enforces strict task (`problem_type`), `target_column`, and `input_schema_fingerprint` compatibility across versions.
  - Enforces atomic sequential version numbering (`v1`, `v2`, ...) and full `ModelLifecycleEvent` transition history.
  - Evidence-gated lifecycle states: transitioning to `validated` requires a genuine completed `ModelEvaluation` record; transitioning to `preferred` atomically swaps the `preferred_version_id` alias.
  - **Honest Non-Deployment Disclosure:** Lifecycle labels (`candidate`, `validated`, `preferred`, `archived`) organize local models only and do **NOT** imply automated production deployment approval. External `.joblib`/`.pkl` model binary uploads are strictly disabled.
- **Structured Model Cards (`backend/app/lifecycle/model_cards.py`):** Explicitly separates `auto_generated_facts` (provenance, metrics, validation protocol, artifact checksum, environment) from `user_provided_descriptions` (`intended_use`, `user_limitations`, `description`), never fabricates missing environment snapshots or fairness audits, includes a high-stakes suitability disclaimer, and exports to JSON and Markdown.

### 1.5 Forward & Backward Artifact Lineage
- **Bounded Acyclic DAG (`backend/app/lifecycle/lineage.py`):** Traverses forward and backward provenance across datasets, dataset versions, preprocessing configs, experiments, snapshots, splits, training/optimization runs, candidates/trials, fitted artifacts, registered models/versions, evaluations, explainability runs, and reproductions (capped at `<= 150` nodes) and explicitly surfaces `missing_references` instead of silently hiding broken provenance.

### 1.6 Execution Environment, Portable Manifests & Controlled Reproduction
- **Environment Snapshots (`backend/app/lifecycle/environment.py`):** Captures real Python/OS/CPU/package versions via `importlib.metadata` and pure-Python `.git/HEAD` reads (zero `subprocess`, zero secrets, zero OS filesystem paths).
- **Reproduction Manifests (`backend/app/lifecycle/reproduction_manifest.py`):** Strict Pydantic v2 declarative JSON manifests with deterministic SHA-256 integrity hashing and tamper detection.
- **Controlled Reproduction Engine (`backend/app/lifecycle/reproduction_engine.py`):** Runs an 8-point preflight check and dispatches controlled reruns (`reproduce_configuration`, `reproduce_split`, `reproduce_selected_model`, `reproduce_optimization_search`) through Milestone 11's `UnifiedJobRuntime` without overwriting reference runs or triggering held-out test evaluations.
- **Tolerance-Aware Verification (`backend/app/lifecycle/reproduction_verification.py`):** Verifies dataset checksum, split ID, primary metric deltas, fold-level deltas, and environment diffs within explicit tolerances (`numerically_consistent`, `within_tolerance`, `diverged`, `unverifiable`) alongside an honest disclosure that bit-for-bit determinism cannot be guaranteed across differing OS, CPU/BLAS, or library versions.

### 1.7 Compatible Historical Comparison, Organization, Portability & Reference Guards
- **Historical Comparison (`backend/app/lifecycle/historical_comparison.py`):** Compares historical training runs, optimization runs, and registered model versions; automatically disables numeric ranking (`ranking_allowed=False`) and switches to descriptive side-by-side mode whenever dataset checksums, splits, problem types, metrics, or held-out vs. development protocols differ.
- **Tags & Notes (`backend/app/lifecycle/organization.py`):** Unicode-safe tag normalization and HTML/JS-sanitized categorized notes.
- **Safe Export & Untrusted Import (`backend/app/lifecycle/{exporter,importer}.py`):**
  - Exports (`json_config`, `reproduction_manifest`, formula-safe `csv_metrics`, `markdown`) omit raw dataset rows, secrets, OS paths, and model binaries (`X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, `Content-Disposition: attachment`).
  - Untrusted JSON imports enforce a 512 KiB size cap, reject `.pkl`/`.joblib`, NUL bytes, non-finite `NaN`/`Infinity`, and forbidden keys (`__reduce__`, `storage_key`), and require explicit user review confirmation (`confirmed_review=True`) before creating a fresh local `draft` experiment.
- **Reference-Aware Lifecycle Guards (`backend/app/lifecycle/reference_lifecycle.py`):** Inspects dependencies across active jobs, non-archived registered model versions, experiments, splits, and immutable evaluations; strictly blocks deletion of artifacts referenced by active jobs or non-archived model versions (`HTTP 409`) and marks deleted dataset versions `status="missing"` while preserving audit metadata.

---

## 2. Frontend Workspaces

- **Experiment Lifecycle Hub (`#/experiments/<id>/hub`):** Overview KPIs, pin/archive/restore controls, dataset version binding, Activity Timeline, Configuration Version Diffs, Interactive Accessible SVG Lineage Graph (with table fallback), Tags & Notes, and Export/Import Portability.
- **Dataset Versions Tab (`#/datasets/<id>` -> `Versions`):** Immutable version list, versioned CSV/XLSX upload, compatibility comparison, restore active pointer, and dependency inspection before deletion.
- **Centralized Model Registry (`#/models`):** Search/filter models, register from internal trusted artifacts, version history, evidence-gated lifecycle transitions, SHA-256 integrity checks, Model Card viewer/Markdown export, and embedded SVG Lineage Graph.
- **Reproducibility Workspace (`#/reproducibility`):** Preflight inspector, mode selector, Job Center execution launch, and tolerance-aware verification report viewer.
- **Historical & Registry Comparison (`#/evaluations/compare` -> `Historical & Registry Comparison`):** Cross-experiment comparison including registered model versions with compatibility gating.

---

## 3. Explicit Scope Boundaries

- **Not included in Milestone 12:** External model binary export/download (`GET /api/models/{id}/download`), ONNX export, external `.joblib`/`.pkl` binary upload/import, single/batch prediction serving (`POST /api/models/{id}/predict`), model deployment/drift monitoring, multi-user authentication/RBAC, or external MLOps platforms.
