# ADR 0002: Committed Hash-Verified Model Artifacts

Status: Accepted

## Context

The ChurnOps platform comprises multiple operational surfaces: a FastAPI REST serving microservice (`churn serve`), a Streamlit analytics dashboard (`churn dashboard`), and an automated CI/CD test suite. All of these components depend on a serialized production model artifact (`models/model.joblib`, with `best_model.joblib` supported as a legacy fallback) and its accompanying metadata (`models/metadata.json`).

Requiring every developer, evaluator, or CI runner to execute a full training and Bayesian hyperparameter search pipeline before running the application introduces significant friction:
1. Training and 5-fold cross-validation take 30+ seconds (and Optuna studies longer), slowing down container builds and automated test runs.
2. Stochastic optimizations could produce slight variations in holdout decision thresholds without a fixed baseline.
3. Completely offline or air-gapped environments would fail if dependent on remote artifact downloads.

However, committing binary files directly into Git can cause repository bloat and risks silent corruption or tampering if unmonitored.

## Considered Options

- **Download on Container / Application Boot**:
  Fetch the active champion model from cloud storage (AWS S3, Azure Blob, or MLflow Model Registry) during startup.
  *Rejected*: Introduces external network dependencies, requires cloud credentials during local evaluation, and breaks zero-setup developer workflows.

- **Train on Missing Artifact**:
  Automatically invoke `run_training()` if `models/model.joblib` is absent on boot.
  *Rejected*: Unpredictable cold-start latency (30–60s) during API startup and CI runs, with potential resource contention.

- **Git Large File Storage (Git LFS)**:
  Track binary files via Git LFS pointers.
  *Rejected*: Introduces extra client-side tooling requirements (`git-lfs`), storage/bandwidth quotas on hosting platforms, and complexity for graders/evaluators. The committed serialized model (`models/model.joblib`, ~16 MB) remains practical to track directly in Git.

- **Committed Hash-Verified Artifact with Registry Follow-Up (Chosen)**:
  Commit the production `models/model.joblib` and `models/metadata.json` directly to the repository. The model loader (`ModelBundle.load()` in `final_project.registry`) parses `metadata.json` (tracking creation timestamp, feature names, optimal cutoff, and `model_sha256`). When `metadata.json` is present, valid, and provides a non-empty `model_sha256`, `ModelBundle.load()` computes the artifact's SHA-256 digest and refuses to unpickle (`ValueError`) on mismatch. When `metadata.json` is absent, empty/unparseable, or lacks `model_sha256`, checksum verification is skipped and `joblib.load()` proceeds (synthesizing default `ModelMetadata` with the computed hash if metadata could not be loaded). A clear future path is established to migrate to an enterprise Model Registry (e.g., MLflow Registry or S3) when model versions scale.

## Consequences

### Positive
- **Zero-Setup Cold Start**: Any developer or container environment can immediately execute `churn serve`, `churn dashboard`, or `uv run pytest` with zero pre-training prerequisites.
- **Reproducibility**: All downstream evaluations, dashboard visualizations, and API inference responses operate against an identical, deterministic model checkpoint.
- **Deterministic CI**: Hermetic tests run reliably without external network calls or prolonged training steps.

### Negative / Trade-Offs
- The Git repository tracks a ~16 MB binary blob (`models/model.joblib`).
- Updating the production model requires creating a new commit with the replaced artifact and updated `metadata.json` (including refreshed `model_sha256`).
- Checksum enforcement depends on a valid `metadata.json` containing `model_sha256`; callers loading bundles without `model_sha256` do not get tamper detection.

## Follow-up Action
Future enterprise milestones can decouple artifact storage by introducing an external MLflow Model Registry or S3/GCS-backed artifact store with automated CI-driven promotion.
