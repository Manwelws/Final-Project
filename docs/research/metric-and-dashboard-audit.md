# Metric & Dashboard Discrepancy Audit

> **Ticket:** [#86](https://github.com/Manwelws/Final-Project/issues/86) (Map [#84](https://github.com/Manwelws/Final-Project/issues/84) — ChurnOps 5-Day Demo Overhaul & Operations Copilot)
> **Scope:** Read-only, code-verified audit of `simulation.py`, `drift.py`, `domain/risk.py`, `registry.py`, `evaluation.py`, `serving/api.py`, `dashboard/{app,state,styles}.py`, all 5 dashboard pages, and generated artifacts (`data/drift/drift_metrics.csv`, `models/metadata.json`, `models/retrained/`, MLflow SQLite stores).

---

## Executive Summary

1. **Live AUC inflation (`0.9702` at Week 3; `0.9569`/`0.9545`/`0.9466` at Weeks 4/6/8) is caused by two compounding in-sample leakage bugs** in `src/final_project/simulation.py`, not genuine post-drift model superiority:
   - **Week 3 (`0.9702`)**: `base_production_model` (`models/model.joblib`, trained on 80% of all 7,043 rows) is scored directly on Week 1's batch (`N=749`), where **75.17% (563/749) of rows were in its own training set** (`1.0000` in-sample AUC vs `0.8476` out-of-sample AUC). This permanently poisons `best_recent_auc = 0.9702`.
   - **Weeks 4, 6, 8 (`0.9569`, `0.9545`, `0.9466`)**: `recent_window_weeks = 2` evaluates `model_retrain` on `[w-1, w]` immediately after retraining on `<= w-1`, making **45–50% of `recent_live` exact in-sample training rows**.
   - **Consequence**: Week 5 fires a **false-positive performance-decay retrain** on 100% pre-drift labels (`feature_available_week` 2–3), and Page 3's headline (`0.9466`, `+0.110 vs Never-Retrain`) compares a 50%-in-sample metric against an honest out-of-sample static reference (`0.8363`).
2. **Cost-Optimal Cutoff (`0.10`) vs `HIGH_RISK_THRESHOLD` (`0.50`) creates an operational & UI contradiction**:
   - At `0.10`, **62.24% (877/1,409)** of holdout customers are flagged (`pred=1`), and **63.51% (557/877)** of flagged accounts fall in the `Medium` tier (`0.10 <= p < 0.50`, observed churn rate `26.39%` — essentially the `26.54%` base rate, with `73.6%` false positives).
   - Page 4 displays an **Amber** gauge for `Medium` customers but a **Crimson** `"🚨 CHURN RISK DETECTED"` banner, and none of the 3 quick-select presets exercises the `Medium` tier.
3. **Every dashboard page has verified data-binding, UX, or API-integration gaps**, led by Page 1's disconnected ROI simulator (hardcoded `$1,080` ARR vs actual `$777.14` ARR; ignores precision and `cost_fp`), synthetic `CUST-1001` IDs, Page 3's illustrative-only decay slider, Page 4's mislabeled `"Log-Odds"` SHAP axis (model is probability-space RandomForest) and hardcoded `"~68%"`/`"~45%"` impact claims, and silent API fallback with no `/explain` integration.

---

## 1. Live AUC Inflation Root-Cause Audit

### 1.1 Observed Discrepancy in Artifacts

From `data/drift/drift_metrics.csv` and `models/retrained/week_{3,5,7}/metrics.json`:

| Week | `n_labeled` | `feature_available_week` in `recent_live` | `never_retrain_auc_reference` | `retrain_model_auc_recent` | `auc_on_static_reference` | `retrained` | `trigger_reason` |
|---:|---:|---|---:|---:|---:|:---:|---|
| 1 | 0 | — | — | — | — | False | `awaiting label release` |
| 2 | 0 | — | — | — | — | False | `awaiting label release` |
| 3 | 749 | `[1]` (`N=749`) | `0.8363` | **`0.9702`** | `0.8302` | True | `initial training` |
| 4 | 1,647 | `[1, 2]` (`749 + 898`) | `0.8363` | **`0.9569`** | — | False | `monitoring` |
| 5 | 2,545 | `[2, 3]` (`898 + 898`) | `0.8363` | `0.8630` | `0.8340` | True | `performance decay: recent AUC 0.8630 < best 0.9702 - 0.05` |
| 6 | 3,442 | `[3, 4]` (`898 + 897`) | `0.8363` | **`0.9545`** | — | False | `monitoring` |
| 7 | 4,339 | `[4, 5]` (`897 + 897`) | `0.8363` | `0.8377` | `0.8399` | True | `performance decay: recent AUC 0.8377 < best 0.9702 - 0.05` |
| 8 | 5,236 | `[5, 6]` (`897 + 897`) | `0.8363` | **`0.9466`** | — | False | `monitoring` |

### 1.2 Root Cause A — Production Model Train-Set Leakage at Week 3 (`0.9702`)

- **Code locations:** `src/final_project/simulation.py:266-276`, `simulation.py:446-457`, `src/final_project/pipeline.py:121-125`, `models/metadata.json:52`.
- **Mechanism:**
  1. `models/model.joblib` (`RandomForestClassifier`, unpruned default trees) was refitted on `train + val = 5,634` rows (80% of `data/processed/X_features.csv`).
  2. `SimulationRunner` loads this already-fitted artifact as `base_production_model` (`simulation.py:269-273`), then shuffles all 7,043 rows into `reference` (15%, `N=1,056`) and `population` (85%, `N=5,987`) (`simulation.py:118-125`).
  3. At Week 3, `model_retrain` is still `None`, so `simulation.py:446` evaluates `active_model = base_production_model` on `X_recent` (Week 1 batch, `N=749`).
  4. **Verified decomposition on Week 1 (`N=749`)**:
     - **563 rows (75.17%)** were in `base_production_model`'s training set → ROC-AUC = **`1.0000`** (exact memorization).
     - **186 rows (24.83%)** were in the holdout test set → ROC-AUC = **`0.8476`** (honest out-of-sample, matching `holdout_roc_auc = 0.8436`).
     - Blended across all 749 rows → ROC-AUC = **`0.9702`**.
  5. `simulation.py:457` immediately calls `self.monitor.update_best_auc(0.9702)`, setting the decay trigger bar to `0.9702 - 0.05 = 0.9202` for the entire simulation.
- **Why `never_retrain_auc_reference` (`0.8363`) and `auc_on_static_reference` (`0.8302–0.8399`) are NOT inflated:** Both `model_never` (`simulation.py:335-336`) and `model_retrain` (`simulation.py:484-485`) are **cloned** (`sklearn.base.clone`) and freshly fitted on slices of `master` (strictly disjoint from `reference`), then scored on `X_ref`. *(Note: `reference` itself shares 84.66% = 894/1,056 rows with `base_production_model`'s training set, so evaluating uncloned `base_production_model` on `X_ref` would also leak.)*

### 1.3 Root Cause B — Rolling 2-Week Window In-Sample Overlap at Weeks 4, 6, 8 (`0.9569`, `0.9545`, `0.9466`)

- **Code locations:** `src/final_project/simulation.py:38`, `simulation.py:397`, `simulation.py:420-424`, `simulation.py:484-485`.
- **Mechanism:**
  - `recent_window_weeks = 2` defines `recent_live` at Week $w$ as all rows with `label_release_week in [w - 1, w]`.
  - Whenever retraining fires at Week $w - 1$, `model_retrain` fits on ALL `labeled_data` with `label_release_week <= w - 1`.
  - On the very next week $w$, the comment at `simulation.py:441` claims `"R1-1: strictly out-of-sample"`, **but the `label_release_week == w - 1` half of `recent_live` was literally in `model_retrain`'s training set one week earlier**:
    - **Week 4 (`0.9569`)**: Trained at Week 3 on W1 (`749`); evaluated on `[W1 (749 in-sample), W2 (898)]` → **45.48% exact in-sample rows**.
    - **Week 6 (`0.9545`)**: Trained at Week 5 on W1–W3; evaluated on `[W3 (898 in-sample), W4 (897)]` → **50.03% exact in-sample rows**.
    - **Week 8 (`0.9466`)**: Trained at Week 7 on W1–W5; evaluated on `[W5 (897 in-sample), W6 (897)]` → **50.00% exact in-sample rows**.
  - This creates the artificial sawtooth pattern (`0.9702 → 0.9569 → 0.8630 → 0.9545 → 0.8377 → 0.9466`).

### 1.4 Root Cause C — False-Positive Pre-Drift Retrain at Week 5 & Returning-Customer Leakage

- **False-positive trigger at Week 5 (`simulation.py:160, 460-466`)**: Drift injection begins at `feature_available_week == 5` (`drift_start_week = 5`). With `label_delay_weeks = 2`, drifted labels are not released until **Week 7** (`label_release_week == 7`). At Week 5, `recent_live` contains `feature_available_week in [2, 3]` (**100% pre-drift**), yet `0.8630 < 0.9702 - 0.05` triggers a performance-decay retrain solely because `best_recent_auc` was poisoned at Week 3.
- **Returning-customer overlap (`simulation.py:139-148`)**: `returning_frac = 0.20` copies 20% of `prev_batch` into the next week with identical `Churn Value` (pre-drift) and slightly shifted `Tenure Months (+1)` / `Monthly Charges (*1.02)`, inflating even non-overlapping weeks (e.g., Week 5 `0.8630` vs holdout `0.8436`).
- **Log mismatch (`simulation.py:328-339`)**: `never_retrain_data` filters `label_release_week < 5` (which selects Weeks 1–2, `N=1,647`), while line 339 logs `(weeks 1-4)`.
- **PSI computation (`src/final_project/drift.py:8-84`)**: `calculate_psi` is mathematically sound (reference quantile bins, Laplace smoothing `epsilon=1e-4`), producing `psi_max ≈ 4.35` on drifted `Monthly Charges` / `Tenure Months` from Week 5 onward.

### 1.5 Recommended Fix Direction (for downstream implementation ticket)
- Evaluate Live AUC strictly on **unseen released labels**: either only the newly released batch (`label_release_week == week`, `recent_window_weeks = 1`) or exclude rows with `label_release_week <= last_retrain_week`.
- At Week 3 (bootstrap), do not score the pre-fitted `base_production_model` on its own training rows; either train on a disjoint pre-simulation slice or initialize `best_recent_auc` from the first strictly out-of-sample evaluation of `model_retrain` (Week 4 on W2).
- Also evaluate `model_never` on the **same** live post-drift window (`never_retrain_auc_recent`) so Page 3 compares Adaptive Retraining vs Never-Retrain apples-to-apples on post-drift data instead of comparing recent live AUC against static pre-drift reference AUC.

---

## 2. Risk Tier vs Cost-Optimal Cutoff Conflict

### 2.1 Code Trace Across Modules

| Module | Symbol / Line | Behavior |
|---|---|---|
| `src/final_project/evaluation.py` | `optimize_threshold` (`L263-313`), `_calibrate_validation_thresholds` (`L329-364`) | Sweeps `0.01..0.99` on validation (`N=705`) under `CostMatrix(cost_fn=200.0, cost_fp=20.0)` (10:1 ratio) → selects `optimal_threshold = 0.10`, `f1_optimal = 0.43`. |
| `models/metadata.json` | `L5`, `L59-96` | Persists `optimal_threshold = 0.1` alongside `threshold_comparison` for `0.50`, `0.43`, and `0.10`. |
| `src/final_project/domain/risk.py` | `HIGH_RISK_THRESHOLD = 0.50` (`L3`), `classify_risk` (`L6-12`) | `High` if `p >= 0.50`; `Medium` if `decision_threshold <= p < 0.50`; `Low` if `p < decision_threshold`. |
| `src/final_project/registry.py` | `ModelBundle.predict_risk` (`L195-225`) | Sets `preds = (probs >= 0.10)` and `risk_tiers = classify_risk(p, 0.10)`. Every `Medium` customer gets `churn_prediction = 1`. |
| `src/final_project/serving/api.py` | `/predict` (`L197-210`), `/predict/batch` (`L231-262`) | Returns `churn_prediction = 1` + `risk_tier = "Medium"` for `0.10 <= p < 0.50` with `threshold_applied = 0.1`. |
| `src/final_project/dashboard/pages/retention_triage.py` | `generate_risk_gauge` (`L144-195`), Decision Banner (`L571-608`) | Gauge bands: Green `[0, 10%]`, Amber `[10%, 50%]`, Red `[50%, 100%]`. Banner branches only on `if pred:` → renders **Crimson** `"🚨 CHURN RISK DETECTED"` even for `Medium` tier! |

### 2.2 Verified Holdout Counts & Percentages (`N = 1,409`, 374 Actual Churners = `26.54%`)

**By Decision Threshold:**

| Threshold | Strategy | Flagged (`pred=1`) | % of Holdout | TP | FP | FN | TN | Precision | Recall | Expected Cost (`$200/$20`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0.10`** | Cost-Optimal (`metadata.json`) | **877** | **62.24%** | 352 | 525 | 22 | 510 | 40.14% | 94.12% | `$14,900` |
| **`0.43`** | F1-Optimal | **400** | **28.39%** | 243 | 157 | 131 | 878 | 60.75% | 64.97% | `$29,340` |
| **`0.50`** | Default / `HIGH_RISK_THRESHOLD` | **320** | **22.71%** | 205 | 115 | 169 | 920 | 64.06% | 54.81% | `$36,100` |

**By Operational Risk Tier (`classify_risk(p, 0.10)`):**

| Risk Tier | Probability Band | `churn_prediction` | Holdout Count | % of Holdout | Actual Churners | Observed Churn Rate | Share of All Flagged (`N=877`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Low** | `[0.00, 0.10)` | `0` | 532 | 37.76% | 22 | 4.14% | — |
| **Medium** | `[0.10, 0.50)` | **`1`** | **557** | **39.53%** | 147 | **26.39%** | **63.51%** (410 FPs = 73.6% FP) |
| **High** | `[0.50, 1.00]` | **`1`** | 320 | 22.71% | 205 | 64.06% | 36.49% (115 FPs = 35.9% FP) |

### 2.3 Specific Conflicts Identified

1. **Majority-portfolio intervention volume**: At `0.10`, 62.24% of all customers trigger `"Retention Intervention Authorized"`, and 63.51% of those flagged accounts are `Medium`-tier customers whose observed churn rate (`26.39%`) is indistinguishable from the overall base rate (`26.54%`).
2. **Crimson-vs-Amber UI dissonance (`retention_triage.py:151-157, 571-590`)**: A `Medium`-tier customer (`0.10 <= p < 0.50`) shows an Amber gauge bar directly above a Crimson (`#EF4444`) `"🚨 CHURN RISK DETECTED"` banner, with no differentiation in action plan intensity between `Medium` (lightweight automated nudge) and `High` (concierge/discount escalation).
3. **Blind spot in Page 4 presets (`retention_triage.py:26-93`)**: Verified model scores for the 3 presets are:
   - `High Risk New Customer`: `prob = 0.8900`, `pred = 1`, `tier = High`
   - `Loyal Long-Term Customer`: `prob = 0.0200`, `pred = 0`, `tier = Low`
   - `Drifted High-Charge Customer`: `prob = 0.6300`, `pred = 1`, `tier = High`
   None of the presets demonstrates the `Medium` tier despite it being the largest segment (39.53%).

---

## 3. Complete Dashboard, Backend & Artifact Discrepancy Inventory

### 3.1 Page 1 — Executive KPI Overview (`src/final_project/dashboard/pages/kpi_overview.py`)

| # | Lines | Severity | Finding |
|---|---|---|---|
| 1 | `L414-499` | **High** | **Disconnected ROI Simulator**: Hardcodes `target_cohort_size=1200`, `save_rate=35%`, `offer_cost=20`, and `arr_per_customer=1080.0` (`"$90/mo average"`). Actual dataset mean `Monthly Charges` is **`$64.76/mo`** (`$777.14` ARR) and mean `CLTV` is **`$4,400.30`** (unused). Formula `saved_churners = target_cohort_size * (save_rate / 100)` (`L456`) assumes **100% precision** (every targeted customer would have churned!), ignoring the model's `40.14%` precision at `0.10`. Also ignores the top expander's `cost_fp` slider (`L183-190`). |
| 2 | `L76` | **Medium** | **Synthetic `CUST-1001` IDs**: Fabricates `CUST-1001`..`CUST-8043` from row index because `Telco_customer_churn_cleaned.csv` dropped `CustomerID` (present in `data/raw/Telco_customer_churn.xlsx`, e.g., `3668-QPYBK`). Also mismatches `simulation.py:119` (`"0"`..`"7042"`). |
| 3 | `L552-571` | **Medium** | **Cohort Explorer lacks model predictions**: Displays only historical ground-truth `Status` (`Churned`/`Retained`) and truncates preview to `.head(150)`; does not show predicted churn probability or operational risk tier. |
| 4 | `L217-259` vs `L541-550` | **Low** | **Mixed component styling**: Top KPIs and ROI cards use custom `render_metric_card()` (`st.html`), while Cohort Explorer uses raw `st.metric()`. |
| 5 | `L211-258` | **Low** | **Mixed population scopes in top KPI row**: Cards 1–2 reflect full dataset (`N=7,043`), while Cards 3–4 reflect holdout (`N=1,409`), only clarified in a caption at `L268`. |

### 3.2 Page 2 — Model Benchmark & Diagnostics (`src/final_project/dashboard/pages/model_diagnostics.py`)

| # | Lines | Severity | Finding |
|---|---|---|---|
| 1 | `L435-463` | **Medium** | **Live CV compute on expander open**: Expanding "Candidate model leaderboard" executes 5-fold CV synchronously on `X_train` (slow for `"All supported candidates"` including MLP, Stacking, Voting), with no precomputed artifact cache on disk. |
| 2 | `L378` | **Low** | **Hardcoded `CostMatrix()`**: Cannot vary `C_FN`/`C_FP` or decision threshold on Page 2 (unlike Page 1), always evaluating at `$200/$20` and `metadata.optimal_threshold`. |

### 3.3 Page 3 — Drift & Retraining Monitor (`src/final_project/dashboard/pages/drift_monitor.py`)

| # | Lines | Severity | Finding |
|---|---|---|---|
| 1 | `L331-345` | **High** | **Non-functional / illustrative-only Exponential Decay slider**: `decay_rate_slider` (`0.50–0.99`) only redraws the static math curve $w = r^{\text{age}}$ and one bullet (`r**4`). It does **not** rerun `SimulationRunner` or alter drift metrics/retraining triggers. Furthermore, `L341` hardcodes `(0.85^weeks_old)` in the text even when the slider is moved! |
| 2 | `L260-264`, `L297-304` | **High** | **Misleading headline KPI**: Displays `"Live Retrained AUC: 0.9466 (+0.110 vs Never-Retrain) — Post-drift recovery"`, comparing Week 8's 50%-in-sample `retrain_model_auc_recent` (`0.9466`) against `never_retrain_auc_reference` (`0.8363`, static pre-drift reference). |
| 3 | `L115-123` | **Low** | **Hardcoded drift onset line**: `fig.add_vline(x=5, ...)` is hardcoded instead of reading `SimulationConfig().drift_start_week` or detecting from `drift_df`. |
| 4 | `L167-168` | **Low** | **PSI heatmap color saturation**: `zmax=1.0` clips all severe PSI values (`>= 1.0`) to identical red, masking the 4× severity jump (`4.36` on `Monthly Charges`). |
| 5 | `state.py:114-135` | **Low** | **Unused artifact loader**: `load_retraining_logs()` loads `models/retrained/week_N/metrics.json` (which stores the honest `auc_on_static_reference`), but no page imports or renders it. |

### 3.4 Page 4 — Live Retention Scoring & Triage (`src/final_project/dashboard/pages/retention_triage.py`)

| # | Lines | Severity | Finding |
|---|---|---|---|
| 1 | `L238` | **High** | **Mislabeled SHAP X-Axis**: Labels x-axis `"Net SHAP Value (Log-Odds Impact on Churn)"`, but `models/model.joblib` is `RandomForestClassifier`, whose `shap.TreeExplainer` outputs **probability-space** attributions, not log-odds. |
| 2 | `L112-131`, `L391`, `L551-557` | **High** | **API-vs-in-process gap & silent fallback**: `use_fastapi` defaults to `False` and hardcodes `http://localhost:8000`. If API call fails, it silently falls back to local `ModelBundle` (`logger.debug` only — zero UI warning). Even when `use_fastapi=True` succeeds for `/predict`, `explain_customer_instance(bundle.model, encoded_df)` (`L557`) **always runs in-process** and never calls `POST /explain` (nor caches `TreeExplainer`, unlike `serving/api.py:104-110`). |
| 3 | `L268-269`, `L281`, `L313`, `L327` | **Medium** | **Hardcoded unsourced recommendation claims**: Claims `"mitigating baseline hazard by ~68%"` and `"where ~45% of first-year churn occurs"` with no data/model backing, and hardcodes `$12.50/mo`, `$25`, `$15/mo` credits disconnected from `CostMatrix.cost_fp = $20`. |
| 4 | `L571-590` | **Medium** | **Banner/gauge color conflict for `Medium` tier**: Always renders crimson `#EF4444` when `pred == 1`, contradicting the amber gauge. |
| 5 | `L572, L592` vs `L652` | **Low** | **Mixed HTML rendering**: Uses `st.markdown(..., unsafe_allow_html=True)` for the decision banner and `st.html(...)` for recommendation cards. |

### 3.5 Page 5 — MLflow Experiment Hub (`src/final_project/dashboard/pages/experiment_hub.py`) & MLflow Stores

| # | Lines | Severity | Finding |
|---|---|---|---|
| 1 | `L157-160`, `.gitignore:16-17` | **Medium** | **Empty state in clean clones**: `mlruns/` and `*.db` are gitignored, so `mlflow.db` is absent on fresh checkouts and Page 5 renders only an info banner unless `churn train --tune` is executed locally. |
| 2 | `tests/test_dashboard.py:452-464`, `state.py:181-191` | **Low** | **Stray `nonexistent_mlflow.db` origin**: Earlier test runs before `load_mlflow_runs` added the pre-existence check created `nonexistent_mlflow.db` in developer working trees; because `*.db` is gitignored, stale copies persist across git operations until manually removed. |
| 3 | `L252-263` | **Medium** | **Box plot ignores active filters**: `generate_parameter_scatter(filtered_df, ...)` respects the algorithm/status filter toolbar, whereas `generate_algorithm_comparison_box(runs_df)` passes unfiltered `runs_df`. |
| 4 | `L63-74`, `L121-132` | **Low** | **Duplicated color map**: Identical 10-entry algorithm color dict is hardcoded twice. |

### 3.6 App Shell, State & FastAPI Serving (`app.py`, `styles.py`, `serving/api.py`)

| # | File & Lines | Severity | Finding |
|---|---|---|---|
| 1 | `dashboard/app.py:28-38, 63` | **Medium** | **Uncached synchronous health probe on every rerun**: `check_fastapi_health()` makes a blocking HTTP request (0.6s timeout) to hardcoded `http://localhost:8000/health` on every Streamlit rerun (not configurable via env var). When online, shows `"API SERVICE ONLINE (8000)"` even though all 5 pages default to in-process execution. |
| 2 | `serving/api.py:113-150` | **Medium** | **`/health` returns 200 `"healthy"` even when model is unloaded**: If `app.state.bundle is None`, `/health` still returns HTTP 200 with `algorithm="unloaded"`, causing `app.py`'s sidebar badge to falsely report `"API SERVICE ONLINE (8000)"` (should probe `/ready` or check `algorithm != "unloaded"`). |
| 3 | `dashboard/app.py:111` | **Low** | **Hardcoded sidebar status**: Always prints `Retraining: Adaptive Exponential` even if no simulation artifacts exist. |
| 4 | `dashboard/styles.py:27, 230, 278, 319` | **Low** | **External font dependency & mixed HTML injection**: `@import url('https://fonts.googleapis.com/...')` fails offline; injects global CSS via `st.markdown(..., unsafe_allow_html=True)` while cards use `st.html(...)`. |
