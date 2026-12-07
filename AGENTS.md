# AGENTS.md — Final Project (Churn Retraining Pipeline)

## Project
uv-managed Python project (Python 3.14). Core dependencies: `pandas`, `numpy`, `matplotlib`, `openpyxl`, `scikit-learn`, `xgboost`, `lightgbm`, `optuna`, `mlflow`, `fastapi`, `uvicorn`, `streamlit`, `plotly`, `joblib`, `shap`, `google-genai`, `httpx`. Per [ADR 0001](docs/adr/0001-simulator-uses-production-model.md), the simulator loads the production-trained model artifact (`models/model.joblib`, falling back to `best_model.joblib`) produced by `final_project.pipeline` rather than a hand-rolled proxy.

## How to run
```bash
uv run python notebooks/simulate_retraining.py
# or via the unified CLI:
uv run churn simulate
```
Run from the project root. It reads `data/processed/X_features.csv` and `y_target.csv`, simulates 8 weekly batches with 2-week label lag, injects covariate + concept drift at weeks 5–8, and triggers retraining on performance decay via prequential (test-then-train) Live AUC. Outputs go to `data/live/`, `data/reference/`, `data/drift/`, and `models/retrained/`.

A hermetic test suite of 276 tests across 27 test modules (including `tests/test_demo_readiness.py`) exists (`uv run pytest -q`). GitHub Actions CI (`.github/workflows/ci.yml`) runs `uv run ruff check .`, `uv run pytest -q`, and `docker build -t churnops:ci .` on pushes and PRs to `master`. Verify changes locally with `uv run ruff check .` and `uv run pytest -q`.

## Data paths (source of truth)
- `data/processed/X_features.csv` — 7,043 × 27, all numeric, 0 NaNs
- `data/processed/y_target.csv` — Churn Value (5,174 retained / 1,869 churned)
- `data/processed/Telco_customer_churn_cleaned.csv` — full cleaned dataset
- `data/raw/Telco_customer_churn.xlsx` — source Excel (7,043 × 33)

## Live data layout (produced by simulator)
- `data/live/features/week_N_features.csv` — features available at week N
- `data/live/labels/week_N_labels.csv` — labels released at week N+2 (2-week lag)
- `data/live/pending/` — weeks awaiting label release (weeks 7–8 after a run)
- `data/reference/X_reference.csv`, `y_reference.csv` — static pre-drift holdout (15% of cleaned population) used for weekly PSI baseline and static AUC evaluation
- `data/drift/drift_metrics.csv` — per-week PSI and AUC for both strategies
- `models/retrained/week_N/metrics.json` — retraining artifacts (week 7 trigger)

## Simulator behavior (verified)
Uses a strictly disjoint **30/15/55** split (30% pre-simulation baseline clone, 15% static reference, 55% streaming population) and strict **prequential (test-then-train)** `Live AUC` with zero in-sample leakage. No pre-drift retrains fire; retraining triggers at **week 7** (`performance decay: recent AUC 0.7720 < best 0.8587 - 0.05`, peak pre-drift `best_retrain_auc` `0.8587` at week 4). At week 8, the retrained model recovers to `0.8358` `Live AUC` vs `0.8122` for the frozen `never_retrain_auc_live` baseline, while `never_retrain_auc_reference` holds flat at `0.8308` AUC on the static reference slice. Drift starts at week 5 (`Monthly Charges` ×1.25, `Tenure Months` ×0.70, 30% label flip on high-charge retained), producing `psi_max` `2.7779` (driven by `Tenure Months`) and `psi_mean` `0.1713`.

## Repo layout
- `src/final_project/` — production Python package (`churn` / `final-project` CLI including `churn demo` single-command launcher, training, evaluation, SHAP explainability, drift/simulation, `analytics.py` Streamlit-free cohort/ROI/What-If analytics, `copilot/` Operations & Retention Copilot, FastAPI serving including `POST /chat`, Streamlit dashboard with `API Connected` / `Standalone` FastAPI wiring, right-side Copilot drawer, and non-mutating in-memory `Simulation settings` & `Train & Evaluate Candidate` tools)
- `docs/architecture.md` — canonical system architecture, module dependency map, CLI/API contracts, Docker/MLflow/CI setup, and subsystem ownership
- `notebooks/cleaning_for_retraining.ipynb` — cleaning notebook (complete, verified)
- `notebooks/simulate_retraining.py` — simulator script entrypoint
- `docs/Human/projects.md` — upstream curriculum project brief (kept untouched as original course specification)
- `README.md` — operations, architecture, and API documentation

## Conventions
- **Push directly to `master` once gated checks pass**: Do not commit or push directly to `master` while work is unverified. Once `/code-review` is complete, all checks pass (`uv run ruff check .` and `uv run pytest -q`), and all review findings and issues are resolved, merge and push directly to `master` without stopping at an open PR.
- Paths in code are relative to project root (e.g. `data/processed/X_features.csv`).
- Architectural and simulation decisions are documented inline in `src/final_project/simulation.py` (`DECISION` / `ALTERNATIVES CONSIDERED` / `WHY NOT PICKED` blocks) and in `docs/adr/`.

## Agent skills

### Issue tracker

GitHub issues. See `docs/agents/issue-tracker.md`.

### Triage labels

Canonical roles mapped 1:1. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context (`GLOSSARY.md` + `docs/adr/`). See `docs/agents/domain.md`.
