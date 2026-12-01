# AGENTS.md — Final Project (Churn Retraining Pipeline)

## Project
uv-managed Python project (Python 3.14). Core dependencies: `pandas`, `numpy`, `matplotlib`, `openpyxl`, `scikit-learn`, `xgboost`, `lightgbm`, `optuna`, `mlflow`, `fastapi`, `uvicorn`, `streamlit`, `plotly`, `joblib`, `shap`. Per [ADR 0001](docs/adr/0001-simulator-uses-production-model.md), the simulator loads the production-trained model artifact (`models/model.joblib`, falling back to `best_model.joblib`) produced by `final_project.pipeline` rather than a hand-rolled proxy.

## How to run
```bash
uv run python notebooks/simulate_retraining.py
# or via the unified CLI:
uv run churn simulate
```
Run from the project root. It reads `data/processed/X_features.csv` and `y_target.csv`, simulates 8 weekly batches with 2-week label lag, injects covariate + concept drift at weeks 5–8, and triggers retraining on performance decay (rolling 2-week live AUC). Outputs go to `data/live/`, `data/reference/`, `data/drift/`, and `models/retrained/`.

A hermetic test suite of 166 tests across 24 test modules exists (`uv run pytest -q`). GitHub Actions CI (`.github/workflows/ci.yml`) runs `uv run ruff check .`, `uv run pytest -q`, and `docker build -t churnops:ci .` on pushes and PRs to `master`. Verify changes locally with `uv run ruff check .` and `uv run pytest -q`.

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
- `models/retrained/week_N/metrics.json` — retraining artifacts (weeks 3, 5, 7 trigger)

## Simulator behavior (verified)
Retraining triggers at weeks 3 (`initial training`), 5 (`performance decay: recent AUC 0.8630 < best 0.9702 - 0.05`), and 7 (`performance decay: recent AUC 0.8377 < best 0.9702 - 0.05`). Never-retrain baseline holds flat at `0.8363` AUC on the static reference slice. Drift starts at week 5 (`Monthly Charges` ×1.25, `Tenure Months` ×0.70, 30% label flip on high-charge retained).

## Repo layout
- `src/final_project/` — production Python package (`churn` / `final-project` CLI, training, evaluation, SHAP explainability, drift/simulation, FastAPI serving, Streamlit dashboard)
- `docs/architecture.md` — canonical system architecture, module dependency map, CLI/API contracts, Docker/MLflow/CI setup, and subsystem ownership
- `notebooks/cleaning_for_retraining.ipynb` — cleaning notebook (complete, verified)
- `notebooks/simulate_retraining.py` — simulator script entrypoint
- `docs/Human/projects.md` — upstream curriculum project brief (kept untouched as original course specification)
- `README.md` — operations, architecture, and API documentation

## Conventions
- **Do not commit or push directly to `master` unless gated checks pass**: By default, create a feature/ticket branch (e.g. `feat/issue-<n>`), commit, push, and open a Pull Request. Direct commits/pushes to `master` are allowed **only after** running `/code-review`, confirming all tests pass (`uv run ruff check .` and `uv run pytest -q`), and resolving all review findings and issues (asking the user if required).
- Paths in code are relative to project root (e.g. `data/processed/X_features.csv`).
- Architectural and simulation decisions are documented inline in `src/final_project/simulation.py` (`DECISION` / `ALTERNATIVES CONSIDERED` / `WHY NOT PICKED` blocks) and in `docs/adr/`.

## Agent skills

### Issue tracker

GitHub issues. See `docs/agents/issue-tracker.md`.

### Triage labels

Canonical roles mapped 1:1. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context (`GLOSSARY.md` + `docs/adr/`). See `docs/agents/domain.md`.
