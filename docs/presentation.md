# ⚡ ChurnOps: Executive Presentation & Project Defense Guide

> **Project**: Customer Churn Prediction & Automated Retraining System  
> **Track**: DEPI Machine Learning Engineering — Project 1  
> **Format**: Slide-by-Slide Deck Outline, Live Demo Runbook, and Defense Q&A  
> **Duration**: 15–20 minutes presentation + 10 minutes Q&A  

---

## 📑 Presentation Overview & Agenda

1. **The Business Problem & Financial Opportunity** (Slides 1–2)
2. **Data Pipeline & Exploratory Insights** (Slide 3)
3. **Model Engineering, Ensembles & Bayesian Optimization** (Slides 4–5)
4. **Cost-Utility Threshold Optimization** (Slide 6)
5. **SHAP Model Interpretability & Parent Grouping** (Slide 7)
6. **Continuous Retraining & Drift Architecture (ADR 0001)** (Slides 8–9)
7. **Production Serving & Cloud Deployment Architecture** (Slide 10)
8. **Live System Demonstration Workflow (3-View Workspace & 4-Act Storyboard)** (Slides 11–12)
9. **Future Roadmap & Strategic Enhancements** (Slide 13)
10. **Defense Q&A Preparation** (Reference Appendix)
11. **Day-5 Pre-Flight Verification & Live-Demo Contingency Protocol** (Runbook)

---

## 📽️ Slide-by-Slide Deck Content & Speaker Notes

### Slide 1: Title Slide & Project Identity
* **Headline**: **ChurnOps: Closed-Loop Customer Churn Prediction & Automated Retraining**
* **Subtitle**: An enterprise-grade, financial-loss-calibrated machine learning system for telecommunications customer retention.
* **Presenter Information**: Machine Learning Engineering Team / DEPI MLE Track
* **Visual Elements**:
  - High-level architecture badge (Python 3.14, FastAPI, Streamlit, MLflow, Docker, Scikit-learn, LightGBM, XGBoost, Optuna).
* **Speaker Script**:
  > *"Good morning/afternoon, evaluators and colleagues. Today we present ChurnOps, an end-to-end machine learning system developed to solve one of the most critical challenges in subscription telecommunications: customer churn. Rather than treating churn as an abstract statistical metric, ChurnOps integrates machine learning directly with business economics, real-time explainability, and automated continuous retraining."*

---

### Slide 2: Executive Summary & Financial Problem Formulation
* **Key Points**:
  - Customer acquisition is **5–7× more expensive** than customer retention.
  - Standard machine learning models maximize classification accuracy at a default `0.50` probability cutoff, failing to account for asymmetric business costs.
  - **Asymmetric Cost Matrix**:
    - **Cost of False Negative ($C_{\text{FN}}$)**: **$200.00** (lost future lifetime value from an unaddressed churner).
    - **Cost of False Positive ($C_{\text{FP}}$)**: **$20.00** (cost of a targeted loyalty incentive or discount).
* **Quantified Bottom-Line Impact**:
  - Standard cutoff (`0.50`): Missing 169 churners $\to$ **$36,100** expected business loss.
  - ChurnOps calibrated cutoff (`0.10`): Captures **94.12% of churners** $\to$ **$14,900** expected loss (**$21,200 net savings, 58.7% financial loss reduction**).
* **Speaker Script**:
  > *"In telecommunications, letting an at-risk customer leave costs ten times more than giving them a retention incentive. If we use a naive 0.50 threshold, we miss over half of our churners, resulting in over $36,000 in lost customer lifetime value across our holdout test set alone. By embedding an empirical Cost-Utility loss function into our pipeline, we proved mathematically that a cutoff of 0.10 maximizes return on investment, reducing business loss by nearly 59%."*

---

### Slide 3: Milestone 1 — Data Collection, Cleaning & Exploration
* **Dataset Characteristics**:
  - Telco Customer Churn: 7,043 customer accounts across 33 initial dimensions (source Excel `.xlsx`).
  - Target: Binary Churn Value (5,174 retained / 1,869 churned; ~26.5% base churn rate).
* **Preprocessing Engineering Pipeline**:
  - **Null Handling**: Handled 11 blank spaces in `Total Charges` representing brand-new zero-tenure customers (imputed cleanly to `0.0`).
  - **Continuous Features**: Left **unscaled** — continuous features in `X_features.csv` are not robust-scaled; tree ensembles handle raw scales natively.
  - **Categorical Encoding**: One-hot encoding yielding a strictly numeric, NaN-free $7,043 \times 27$ feature matrix.
  - **Zero Synthetic Distortion**: Native algorithmic class weighting chosen over synthetic oversampling to prevent synthetic sample distortion in one-hot spaces.
* **Speaker Script**:
  > *"In Milestone 1, we sanitized the dataset into an authoritative 7,043 by 27 matrix. All decisions were strictly documented with explicit trade-off rationales. Crucially, we avoided synthetic oversampling to protect against generating artificial points in discrete one-hot categorical spaces, relying instead on algorithmic sample weighting during model optimization. Continuous features were deliberately left unscaled since gradient-boosted trees are scale-invariant."*

---

### Slide 4: Milestone 2 — Model Benchmarking & Multi-Algorithm Exploration
* **Comprehensive Model Evaluation (5-Fold Stratified CV)**:
  | Rank | Model Architecture | Weighting | CV ROC-AUC (mean ± std) | CV PR-AUC (mean ± std) |
  |:---:|---|---|:---:|:---:|
  | 1 | Stacking Ensemble (Tree + Linear → LR) | Unweighted | 0.8629 ± 0.0117 | 0.6842 ± 0.0226 |
  | 2 | Stacking Ensemble (Tree + Linear → LR) | Balanced | 0.8621 ± 0.0124 | 0.6834 ± 0.0239 |
  | 3 | Soft Voting Ensemble (Tree + Linear) | Unweighted | 0.8615 ± 0.0108 | 0.6790 ± 0.0258 |
  | 4 | Soft Voting Ensemble (Tree + Linear) | Balanced | 0.8611 ± 0.0121 | 0.6782 ± 0.0265 |
  | 5 | Bagged Logistic Regression | Unweighted | 0.8591 ± 0.0125 | 0.6802 ± 0.0197 |
  | 6 | Bagged Logistic Regression | Balanced | 0.8590 ± 0.0125 | 0.6794 ± 0.0202 |
  | 7 | Logistic Regression (Scaled) | Unweighted | 0.8589 ± 0.0126 | 0.6796 ± 0.0200 |
  | 8 | Logistic Regression (Scaled) | Balanced | 0.8588 ± 0.0125 | 0.6786 ± 0.0208 |
  | 9 | LightGBM | Balanced | 0.8528 ± 0.0104 | 0.6668 ± 0.0283 |
  | 10 | LightGBM | Native Unweighted | 0.8517 ± 0.0083 | 0.6680 ± 0.0280 |
  | 11 | MLP Neural Network (Scaled) | Unweighted (`MLPClassifier` lacks `class_weight`) | 0.8496 ± 0.0144 | 0.6469 ± 0.0202 |
  | 12 | MLP Neural Network (Scaled) | Native Unweighted | 0.8496 ± 0.0144 | 0.6469 ± 0.0202 |
  | 13 | Random Forest | Balanced | 0.8482 ± 0.0114 | 0.6450 ± 0.0328 |
  | 14 | Random Forest | Native Unweighted | 0.8474 ± 0.0107 | 0.6443 ± 0.0310 |
  | 15 | XGBoost | Native Unweighted | 0.8382 ± 0.0120 | 0.6401 ± 0.0298 |
  | 16 | XGBoost | Balanced | 0.8379 ± 0.0093 | 0.6431 ± 0.0249 |
  | 17 | K-Nearest Neighbors (Scaled) | Native Unweighted | 0.8329 ± 0.0088 | 0.5878 ± 0.0230 |

* **Model Selection Rationale**:
  - The stacking ensemble delivers the top cross-validated ROC-AUC (0.8629), but the production artifact is a `RandomForestClassifier` (ROC-AUC 0.8474 unweighted) chosen for its strong calibration (Brier 0.1373), exact TreeSHAP compatibility, and low-latency inference required for sub-10ms real-time API scoring. LightGBM follows closely at 0.8528 (balanced).
* **Speaker Script**:
  > *"We benchmarked seventeen candidate model configurations using 5-fold stratified cross-validation. While the stacking ensemble led on pure discrimination, we deployed a Random Forest calibrated to a 0.10 cost-optimal threshold, balancing discriminatory power with calibrated probabilities and mathematically exact TreeSHAP explanations for our real-time explanation endpoint."*

---

### Slide 5: Milestone 2 — Bayesian Hyperparameter Tuning & MLflow Tracking
* **Optuna Bayesian Optimization**:
  - Utilized Tree-structured Parzen Estimators (`TPESampler`) with `MedianPruner` across 50 trials.
  - Tuned parameters: `learning_rate` [0.01, 0.20], `n_estimators` [50, 300], `num_leaves` [15, 63] (LightGBM), `subsample` [0.6, 1.0] and `colsample_bytree` [0.6, 1.0] (XGBoost), plus `max_depth`, `reg_alpha`, and `reg_lambda`.
  - **No `min_child_samples`** was tuned.
  - MLflow logging limited to **params, tags, and metrics only** — no artifact serialization inside trials.
* **MLflow Tracking Hub Integration**:
  - Centralized SQLite backend (`mlflow.db`) tracking every nested run, parameter combinations, tags, and cross-validated ROC-AUC / PR-AUC metrics.
  - Full reproducibility and lineage traceability from training to deployment.
* **Speaker Script**:
  > *"To extract maximum performance without manual guessing, we executed Bayesian optimization using Optuna. Every hyperparameter combination, pruning step, and resulting metric was logged to our MLflow tracking repository, providing a complete audit trail for compliance and model governance."*

---

### Slide 6: Milestone 2 — Holdout Evaluation & Cost-Utility Threshold Optimization
* **Holdout Set Performance (1,409 Unseen Customers)**:
  - **ROC-AUC**: `0.8436` | **PR-AUC**: `0.6442` | **Brier Calibration Score**: `0.1373` (<0.15 indicates exceptional probability calibration).
  - **Train / Validation / Holdout**: 4,929 / 705 / 1,409 (70/10/20 stratified); model refit on train+validation (80%), threshold calibrated leak-free on the 10% validation split.
* **Threshold Comparison**:
  | Strategy | Cutoff | Precision | Recall | FN | FP | Expected Financial Loss |
  |---|---|---|---|---|---|---|
  | **Default Baseline** | `0.50` | 0.641 | 0.548 | 169 | 115 | **$36,100** |
  | **Max F1** | `0.43` | 0.608 | 0.650 | 131 | 157 | **$29,340** |
  | **Cost-Optimal (ChurnOps)** | **`0.10`** | 0.401 | **0.941** | **22** | 525 | **$14,900 (-58.7%)** |
* **Speaker Script**:
  > *"When evaluated on our 20% holdout test set, the model achieved a Brier score of 0.137, confirming that our predicted probabilities reflect genuine risk. By dropping the decision threshold from 0.50 to 0.10, we captured 147 additional churning customers, slashing false negatives from 169 down to 22 and saving the enterprise $21,200."*

---

### Slide 7: Milestone 2 — Explainable AI (SHAP Parent Feature Grouping)
* **The Problem with Raw One-Hot Explanations**:
  - One-hot encoding splits categories like `Contract` into three separate features, diluting and confusing frontline retention agents.
* **ChurnOps Innovation — Parent Category Grouping**:
  - Aggregates one-hot dummy attributions back into unified business entities (`Contract`, `Internet Service`, `Payment Method`).
* **Top Global Churn Drivers**:
  1. **Contract Type** (Month-to-month contracts strongly elevate risk).
  2. **Tenure Months** (Low tenure exhibits high vulnerability; high tenure creates loyalty).
  3. **Internet Service / Fiber Optic** (Higher pricing combined with tech-support friction drives departures).
  4. **Total / Monthly Charges** (Price sensitivity thresholds).
* **Speaker Script**:
  > *"A prediction is useless if frontline agents don't understand why a customer is churning. We utilized SHAP TreeExplainer, but introduced an engineering innovation: parent categorical aggregation. Rather than showing fragmented dummy variables, our API and dashboard synthesize attributions into cohesive drivers: Contract, Tenure, and Internet Service, giving customer agents immediate negotiation leverage."*

---

### Slide 8: Milestone 4 — Retraining Simulation & Drift Detection (ADR 0001)
* **Real-World Reality**:
  - Customer behavior changes over time (Covariate Drift), and billing policies alter customer loyalty (Concept Drift).
  - Ground-truth churn labels arrive with a **2-week label lag**.
* **ChurnOps Closed-Loop Simulator (`simulate_retraining.py`)**:
  - Uses a strictly **disjoint 30/15/55 split** (30% pre-simulation Week-0 baseline clone, 15% static reference holdout, 55% streaming population) and scores `Live AUC` strictly **prequentially (test-then-train)** with zero in-sample leakage.
  - Simulates 8 chronological weekly batches under live conditions.
  - **Weeks 1–4**: Baseline steady-state operation (peak pre-drift `Live AUC` `0.8587` at Week 4; zero false retrains).
  - **Weeks 5–8**: Synthetic covariate drift (charges ×1.25, tenure ×0.70) and concept drift (30% label flip on high charges).
* **Dual Monitoring Triggers**:
  1. **Unsupervised Drift**: Population Stability Index (PSI) computed on streaming features (`PSI >= 0.25` → Significant Shift).
  2. **Supervised Performance Decay**: Prequential `Live AUC` decay (`AUC_recent < AUC_best - 0.05`, strict), benchmarked apples-to-apples against `never_retrain_auc_live`.
* **Week 5 Drift Attribution & Trigger Timeline**:
  - `psi_max` `2.7779` driven by **`Tenure Months`** (not `Monthly Charges`); `psi_mean` `0.1713`.
  - Zero pre-drift retrains; retraining triggers at **Week 7** (`recent AUC 0.7720 < best 0.8587 - 0.05`).
  - **Never-retrain baseline** holds flat at **`0.8308` AUC** on static reference (`never_retrain_auc_reference`) and drops to **`0.8122`** on Week 8 live data (`never_retrain_auc_live`).
* **Speaker Script**:
  > *"In ADR 0001, we replaced toy simulator equations with a clean Week-0 clone of our production estimator trained on a disjoint 30% baseline slice, keeping 15% for static reference and 55% for streaming. We evaluate Live AUC strictly prequentially—test-then-train—with zero leakage. When covariate and concept drift hit in week 5, unsupervised PSI jumps to 2.7779 (driven by Tenure Months), and once delayed labels confirm performance decay at week 7 (0.7720 vs 0.8587 peak), automated retraining fires and lifts week 8 out-of-sample AUC to 0.8358 versus 0.8122 for the frozen baseline."*

---

### Slide 9: Milestone 4 — Exponential Sample Weighting Strategy
* **Why Not Retrain on All Historical Data Equally?**:
  - Old customer patterns dilute recent shifts; forgetting all old data causes sample starvation.
* **Exponential Sample Decay**:
  $$w_i = 0.85^{\text{weeks\_old}}$$
  - Recent live data receives full weight ($w=1.0$), while older historical batches decay smoothly.
* **Simulation Verification**:
  - Model adapted rapidly to flipped labels on unseen post-drift batches, outperforming the frozen baseline apples-to-apples on live data.
  - Peak pre-drift `Live AUC` `0.8587` (Week 4); Week 7 trigger at `0.7720`; Week 8 honest out-of-sample recovery to **`0.8358`** vs frozen `never_retrain_auc_live` **`0.8122`** (+0.0236 AUC).
* **Speaker Script**:
  > *"When retraining, we apply exponential sample decay with a factor of 0.85. This ensures the model prioritizes newly adapted customer behaviors while maintaining stability against overfitting, creating an autonomous self-healing machine learning lifecycle."*

---

### Slide 10: Milestone 3 — Production Serving, FastAPI & Container Architecture
* **FastAPI Microservice (`src/final_project/serving/`)**:
  - `GET /health` (Shallow liveness probe; returns model metadata).
  - `GET /ready` (Deep readiness probe; verifies SHA-256 artifact integrity and bundle readiness).
  - `POST /predict` (Single customer real-time inference with risk score and triage tier: **Low, Medium, High**).
  - `POST /predict/batch` (High-throughput portfolio scoring).
  - `POST /explain` (Real-time customer-level SHAP attributions with parent group clustering).
  - `POST /chat` (Stateless **Operations & Retention Copilot** turn backed by 6 read-only grounded tools and a fail-fast `Gemini → OpenRouter → Groq` provider chain).
* **Dual Schema Architecture**:
  - Flexible raw schema for CRM integrations (handles strings like `"Yes"`, `"Month-to-month"`).
  - Preprocessed numeric schema for internal batch workloads.
* **Docker Deployment**:
  - Multi-stage build (Python 3.14-slim, non-root user `appuser`, health probes).
  - Orchestrated via `docker-compose.yml` with port 8000 exposed; single `churn-api` service, models mounted read-only (`./models:/app/models:ro`), `appuser` UID/GID `10001`.
* **Speaker Script**:
  > *"For deployment, we packaged the system into a high-performance FastAPI microservice validated with Pydantic v2. It exposes health, readiness, single, batch, and SHAP explanation endpoints. The application is containerized with a hardened multi-stage Dockerfile adhering to least-privilege security principles and automated health probes."*

---

### Slide 11: Milestone 4 — Interactive 3-View Light-Mode Streamlit Workspace
* **3-View Light-Mode Top-Navigation Workspace (`st.navigation(..., position="top")`)**:
  1. **`Executive overview`**: Grounded holdout portfolio (`N = 1,409`), contract risk concentration, `CostMatrix($200, $20)` ROI economics at `Cost-Optimal Cutoff` `τ = 0.10`, and `Annual revenue` vs `CLTV` toggle.
  2. **`Customer triage`**: Searchable real holdout customer queue, probability-space parent-grouped SHAP attributions, and ephemeral 5-lever **Counterfactual What-If Simulation** with before/after top-3 SHAP shift.
  3. **`Model & drift ops`**: Segmented hub switching between **`Drift & retraining`** (Week 1–8 Timeline Scrubber, Retraining Events table, non-mutating `Simulation settings` popover), **`Model benchmark`** (holdout diagnostic curves + non-mutating live in-memory `Train & Evaluate Candidate` comparison), and **`MLflow experiments`** (Optuna trial ledger & scatter).
* **Native Right-Side Operations & Retention Copilot Drawer**:
  - Wired to `POST /chat` with 6 read-only grounded tools, 3×4 page-aware `st.pills` starter prompts, expandable `st.status` tool traces, and a fail-fast `Gemini 2.5 Flash → OpenRouter → Groq` provider chain.
* **Live API Wiring & Zero Custom CSS Chrome**:
  - Header status badge displays **`API Connected`** (routing `/predict`, `/explain`, and `/chat` through FastAPI `:8000`) or **`Standalone`** (transparent in-process fallback with zero user-facing errors).
  - 100% native Streamlit light-mode components driven by `.streamlit/config.toml` — zero custom CSS glassmorphism or dark-theme overlays.
* **Speaker Script**:
  > *"Our stakeholder workspace is a clean, light-mode 3-view Streamlit application with zero custom CSS glassmorphism. A live header badge confirms whether the dashboard is `API Connected` to FastAPI or running in `Standalone` fallback, and a native right-side Operations & Retention Copilot drawer stays context-aware across Executive overview, Customer triage, and Model & drift ops."*

---

### Slide 12: Live Demonstration Sequence (8–10 Minute 4-Act Zero-Typing Storyboard)
* **Single-Command Launch**:
  ```bash
  uv run churn demo
  ```
  Boots FastAPI (`:8000`), gates on `GET /ready`, injects `CHURN_API_URL`, launches Streamlit (`:8501`) with the `API Connected` badge, and handles clean dual-process teardown on exit.
* **Act 1 (~2 min) — `Executive overview` (Portfolio Economics & Triage Policy)**:
  - Walk through the grounded `N = 1,409` holdout portfolio under `CostMatrix($200, $20)` and `Cost-Optimal Cutoff` **`τ = 0.10`** (`$21,200` net savings, `-58.7%` loss reduction).
  - Contrast the tiered playbooks: **High** (Crimson, $p \ge 0.50$) high-touch specialist call vs **Medium** (Amber, $0.10 \le p < 0.50$) automated low-touch nurture (`$20` soft offer) vs **Low** (Emerald, $p < 0.10$) loyalty track.
  - Flip the **`Annual revenue` vs `CLTV`** toggle to frame exposure both by immediate recurring revenue and lifetime value.
* **Act 2 (~3 min) — `Customer triage` & Counterfactual What-If (Verified Holdout Personas)**:
  - **High-Risk Hero `4873-ILOLJ`** (`71.0%` churn risk, `24 mo` tenure, `$90.35/mo`, `$5,546` CLTV, `y_true = 1`):
    - Apply ephemeral What-If levers: switch Contract to **`Two year`** → risk drops to **`25.0%`** (**`-46.0 pp`**, Medium tier).
    - Apply full retention bundle (**`Two year` + `Tech Support` + `Online Security` + `Credit card (automatic)`**) → risk drops to **`9.0%`** (**`-62.0 pp`**, crosses below `τ = 0.10` into **`Low`** risk) and show the before/after **top-3 SHAP** attribution shift.
  - **Medium-Risk Nurture `2386-OWURY`** (`30.0%` risk, `58 mo`, `$95.30/mo`, `$6,460` CLTV, `y_true = 0`): illustrate an automated nurture candidate (`0.10 ≤ p < 0.50`) where a low-touch `$20` incentive is cost-optimal.
  - **Low-Risk Loyal Benchmark `3831-YCPUO`** (`1.0%` risk, `72 mo`, `$109.50/mo`, `$6,419` CLTV, `y_true = 0`): show protective SHAP drivers (`Two year` contract, long tenure) keeping the account safely below `τ = 0.10`.
* **Act 3 (~2.5 min) — `Model & drift ops` (Drift Timeline, Live Simulation & Candidate Benchmark)**:
  - Scrub the **Timeline Scrubber** **`Week 4 → Week 5 → Week 7/8`**: Week 4 peak `Live AUC` `0.8587` → Week 5 covariate/concept drift onset (`psi_max` `2.7779` driven by `Tenure Months`, `psi_mean` `0.1713`) → Week 7 supervised decay trigger (`0.7720`) → Week 8 out-of-sample recovery (`0.8358` vs frozen `0.8122`).
  - Point to the **Retraining Events** table and open the **`Simulation settings`** popover to show non-mutating live in-memory scenario runs.
  - Switch to **`Model benchmark`** and run a non-mutating live in-memory **`LightGBM (Balanced)`** candidate comparison against the production `RandomForestClassifier`.
* **Act 4 (~1.5–2 min) — `Operations & Retention Copilot` Drawer (Zero-Typing `st.pills`)**:
  - Open the right-side Copilot drawer on `Customer triage` and click the zero-typing pill **`Draft a retention action summary for 4873-ILOLJ`**; expand the **`st.status`** tool trace to prove grounded read-only tool execution (`lookup_customer`, `explain_customer`, `simulate_what_if`).
  - Switch to `Model & drift ops` and click **`Why did the Performance Decay Trigger fire and when?`** to surface the exact Week 7 trigger evidence and Week 8 recovery metrics.
* **Speaker Script**:
  > *"We launch the entire stack with a single command: `uv run churn demo`. In Act 1, we ground the executive team on the 1,409-customer holdout portfolio at cutoff 0.10 and toggle Annual revenue against CLTV. In Act 2, we inspect real holdout account `4873-ILOLJ` at 71.0% risk, apply a Two-year contract to drop risk to 25.0%, then add Tech Support, Online Security, and automatic credit card billing to bring risk down to 9.0%—safely into Low risk—while inspecting the top-3 SHAP shift alongside Medium-risk `2386-OWURY` and Low-risk `3831-YCPUO`. In Act 3, we scrub Weeks 4 through 8 to show the Week 7 retraining trigger and compare a live in-memory LightGBM (Balanced) candidate. Finally, in Act 4, we use zero-typing Copilot starter pills and expand the tool trace to verify every answer is grounded in live model and drift artifacts."*

---

### Slide 13: Future Roadmap & Strategic Next Steps
* **Planned Enhancements**:
  1. **A/B Testing Champion/Challenger Gateway**: Route 90% of live traffic to the production champion model and 10% to newly retrained candidates before automated cutover.
  2. **Automated CI/CD Retraining Trigger**: Replace cron execution with an event-driven webhook that triggers a GitHub Actions / Azure ML retraining job when PSI crosses threshold $0.25$.
  3. **Multi-Region Azure Deployment**: Expand deployment to Azure Container Apps with geo-redundant endpoints and automated auto-scaling.
* **Conclusion**:
  - ChurnOps bridges the gap between theoretical machine learning and enterprise financial execution.
* **Speaker Script**:
  > *"Looking ahead, our architecture is primed for shadow deployment gateways and automated webhook-based retraining triggers. ChurnOps is not merely a model; it is an autonomous, self-monitoring retention ecosystem. Thank you, and we welcome your questions."*

---

## 🎯 Defense Q&A: Anticipated Evaluator Questions & Model Answers

### Q1: Why did you choose a decision threshold of 0.10 instead of 0.50?
> **Answer**:  
> *"In customer churn, the business cost of a False Negative ($C_{\text{FN}}=\$200$, losing a customer's lifetime value) is ten times higher than the cost of a False Positive ($C_{\text{FP}}=\$20$, offering a retention discount to someone who wasn't going to leave). If we use a standard 0.50 cutoff, the model is penalized symmetrically, resulting in 169 missed churners and $36,100 in financial loss on our holdout set. By minimizing the total empirical loss function $\text{Loss} = 200 \times \text{FN} + 20 \times \text{FP}$, the optimal cutoff shifts mathematically to 0.10. This captures 94.12% of all churning customers and yields a net business savings of $21,200."*

### Q2: Why did you select a Random Forest over the higher-scoring stacking ensemble or deep learning?
> **Answer**:  
> *"For tabular customer data with 7,043 rows and discrete categorical features, gradient boosted decision trees and random forests consistently outperform deep neural architectures in both predictive accuracy and calibration, without the risk of extreme overfitting. While the stacking ensemble led on pure cross-validated ROC-AUC (0.8629), we deployed a Random Forest (0.8474) because it offers superior probability calibration (Brier 0.1373), mathematically exact TreeSHAP attributions essential for our real-time explanation endpoint, and sub-10ms inference latency."*

### Q3: How do you handle the 2-week label lag during automated retraining?
> **Answer**:  
> *"In telecommunications, whether a customer has truly churned cannot be determined immediately; a billing cycle grace period is required. Our simulator strictly mirrors this reality: at week $N$, the pipeline only receives ground-truth labels for week $N-2$. During weeks $N-1$ and $N$, the system operates unsupervised, tracking drift via the Population Stability Index (PSI). Once labels arrive at week $N+2$, performance decay is evaluated on recent labeled batches, triggering retraining only when statistical degradation is confirmed (rolling AUC strictly more than 0.05 below the best)."*

### Q4: Why did you group SHAP features into parent categories?
> **Answer**:  
> *"One-hot encoding splits a single domain concept like `Contract` into three collinear binary flags: `Contract_Month-to-month`, `Contract_One year`, and `Contract_Two year`. Presenting raw one-hot values to a non-technical retention agent creates confusion and spreads feature attribution across multiple small bars. By summing the signed SHAP values across child dummy variables back into the parent entity, we provide frontline agents with a clean, interpretable explanation of the primary business drivers."*

### Q5: How is data drift handled in production?
> **Answer**:  
> *"We utilize a dual-trigger architecture backed by a zero-leakage 30/15/55 split. First, unsupervised Population Stability Index (PSI) monitors streaming feature distributions against a reference baseline without needing labels. If PSI >= 0.25, a drift alert is logged (at week 5, `psi_max` `2.7779` driven by `Tenure Months`, `psi_mean` `0.1713`). Second, as delayed labels arrive, prequential (test-then-train) Live ROC-AUC is measured against the best historical performance before those labels ever enter retraining. If AUC drops by strictly more than 0.05 (at week 7, recent AUC `0.7720 < best 0.8587 - 0.05`), automated retraining is triggered using exponential sample decay ($0.85^{\text{weeks\_old}}$), lifting week 8 out-of-sample Live AUC to `0.8358` compared to `0.8122` for the frozen baseline."*

---

## 🚀 Day-5 Pre-Flight Verification & Live-Demo Contingency Protocol

### 1. Pre-Flight Artifact & Quality Gate Verification
Run these checks from the repository root **at least 30 minutes before presenting**:
- **Required Committed & Generated Artifacts**:
  - `models/model.joblib` and `models/metadata.json` (SHA-256 verified production bundle)
  - `data/drift/drift_metrics.csv` (zero-leakage 8-week simulation output with Week 7 retrain & Week 8 recovery)
  - `mlflow.db` (SQLite MLflow tracking store for `Model & drift ops` → `MLflow experiments`)
  - `reports/evaluation_report.md` and `reports/figures/` (holdout evaluation narrative & diagnostic plots)
- **Automated Gate Commands**:
  ```bash
  uv run ruff check .
  uv run pytest -q
  uv run churn demo
  ```
  Confirm `ruff` exits `0`, `pytest` passes **276/276** (including `tests/test_demo_readiness.py`), FastAPI `/ready` returns `200 OK`, and the Streamlit header badge shows **`API Connected`**.

### 2. Cloud LLM API Key & Fail-Fast Provider Chain Check
Verify `.env` (auto-loaded by `uv run churn demo`) exposes at least one live key for the fail-fast provider chain (`Gemini 2.5 Flash → OpenRouter → Groq`):
- `GEMINI_API_KEY` (primary: `Gemini 2.5 Flash`)
- `OPENROUTER_API_KEY` (secondary fallback)
- `GROQ_API_KEY` (tertiary fallback)
- Fire one warmup pill (`Summarize holdout portfolio risk and net ROI`) before the presentation to confirm non-`Unavailable` provider badge and `< 5s` tool-calling latency.

### 3. Live-Demo Contingency Drills
| Failure Scenario | Expected System Behavior | Presenter Action & Talking Point |
|---|---|---|
| **FastAPI `:8000` port conflict or API process stops** | Dashboard header pill flips transparently from `API Connected` to **`Standalone`**; `/predict`, `/explain`, and `/chat` continue seamlessly in-process with zero tracebacks. | Optionally relaunch with `uv run churn demo --api-port 8001`, or continue uninterrupted in `Standalone` mode and highlight the graceful degradation design. |
| **Cloud LLM outage / rate-limit / missing API keys** | `POST /chat` returns `200 OK` with `provider_used="unavailable"` and an honest, non-crashing `Unavailable` badge (never fabricates answers or crashes Streamlit). | Walk through the fail-fast `Gemini → OpenRouter → Groq` chain and show how the same 6 read-only tools already power Acts 1–3 deterministically on-screen. |

### 4. Timed Dry-Run Rehearsal Checklist (Target: 8–10 Minutes)
- [ ] **Dry Run #1 (Full 4-Act Walkthrough)**: Launch via `uv run churn demo`, execute Acts 1–4 with zero typing, verify total elapsed time is within **8–10 minutes** (Act 1 ~2m, Act 2 ~3m, Act 3 ~2.5m, Act 4 ~1.5–2m).
- [ ] **Dry Run #2 (Contingency + Timing Lock)**: Rehearse Act 2 persona transitions (`4873-ILOLJ` → `2386-OWURY` → `3831-YCPUO`), confirm `LightGBM (Balanced)` live benchmark latency, test one contingency fallback (`Standalone` or provider override), and lock final pacing under 10 minutes.

---

## 🛠️ Verification Checklist for Presentation Day

- [x] Lint clean: `uv run ruff check .`.
- [x] Test suite passing: `uv run pytest -q` (**276/276 passing** across 27 modules, including `tests/test_demo_readiness.py`).
- [x] Single-command demo launcher verified: `uv run churn demo` (FastAPI `/ready` gate + Streamlit `API Connected` badge + clean teardown).
- [x] Retraining simulator operational: `uv run churn simulate` / `uv run python notebooks/simulate_retraining.py`.
- [x] Docker build verified: `docker compose build`.
- [x] Evaluation report and figures verified in `reports/evaluation_report.md` and `reports/figures/`.
- [x] All six API routes verified: `/health`, `/ready`, `/predict`, `/predict/batch`, `/explain`, `/chat`.
