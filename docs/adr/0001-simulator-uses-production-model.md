# ADR 0001: Replace Simulator's Hand-Rolled Logistic Regression with Production Model

Status: Accepted (Amended for Zero-Leakage Disjoint Split & Prequential Scoring)

The retraining simulator (`notebooks/simulate_retraining.py`, backed by `final_project.simulation.SimulationRunner`) originally implemented logistic regression and rank-based AUC from scratch to avoid any dependency on scikit-learn. With the production training pipeline (`final_project.pipeline`) producing a trained scikit-learn-compatible model artifact (currently `RandomForestClassifier` in `models/metadata.json`, across candidate families including scikit-learn, XGBoost, and LightGBM), the simulator loads the saved joblib artifact instead of using `SimpleLogisticRegression`. This adds scikit-learn, xgboost, and lightgbm as runtime dependencies for the simulator, breaking the original "no scikit-learn" constraint. We chose this over keeping them independent because the simulator should test how the *actual production model* degrades under drift, not a toy proxy.

## Amendment: Zero-Leakage Disjoint Split & Prequential Scoring

Directly scoring the production `models/model.joblib` weights on streaming rows drawn from the same 7,043-row dataset caused in-sample leakage (inflating pre-drift AUC to ~0.97 and triggering false pre-drift retrains). To guarantee honest out-of-sample drift measurement while keeping the production estimator contract:

- `SimulationRunner` loads `models/model.joblib` (with `models/best_model.joblib` as a fallback) **solely to inherit the production estimator class and hyperparameters**.
- `StreamingBatchEngine` partitions the 7,043-row dataset into three strictly **disjoint** slices: a **30%** pre-simulation baseline training partition (`baseline_frac=0.30`), a **15%** static `Reference Data` holdout (`reference_frac=0.15`), and a **55%** streaming population.
- `SimulationRunner` fits a clean Week-0 baseline **clone** (`sklearn.base.clone`) on the disjoint **30%** baseline training partition (isolated from both the 15% static `Reference Data` and the 55% streaming population) and initializes both the frozen never-retrain baseline and the adaptive retrain champion from that clean clone.
- `Live AUC` is scored strictly **prequentially (test-then-train)** on each newly released batch of ground-truth labels *before* those labels ever enter any retraining fit, with zero in-sample leakage, and is compared apples-to-apples against `never_retrain_auc_live` on the exact same labeled batch.

## Considered Options

- **Keep independent**: Simulator keeps its hand-rolled model. Simpler dependency story, but the drift analysis doesn't reflect real production behavior.
- **Import training code**: Simulator imports from `final_project.pipeline` / `final_project.models` and retrains from scratch each run. Too coupled; the simulator's job is to test a *fixed* model's degradation, not to run full candidate training on startup.
- **Load joblib artifact & clone onto disjoint 30% baseline** (chosen): Simulator loads `models/model.joblib` (with `models/best_model.joblib` as a fallback) to inherit the production estimator class and hyperparameters, fits a clean Week-0 baseline clone on the disjoint 30% pre-simulation partition, and evaluates `Live AUC` strictly prequentially (test-then-train). Clean boundary with zero in-sample leakage — the drift analysis reflects honest out-of-sample production model behavior.
