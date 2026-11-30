# ADR 0001: Replace Simulator's Hand-Rolled Logistic Regression with Production Model

Status: Accepted

The retraining simulator (`notebooks/simulate_retraining.py`, backed by `final_project.simulation.SimulationRunner`) originally implemented logistic regression and rank-based AUC from scratch to avoid any dependency on scikit-learn. With the production training pipeline (`final_project.pipeline`) producing a trained scikit-learn-compatible model artifact (currently `RandomForestClassifier` in `models/metadata.json`, across candidate families including scikit-learn, XGBoost, and LightGBM), the simulator loads the saved joblib artifact instead of using `SimpleLogisticRegression`. This adds scikit-learn, xgboost, and lightgbm as runtime dependencies for the simulator, breaking the original "no scikit-learn" constraint. We chose this over keeping them independent because the simulator should test how the *actual production model* degrades under drift, not a toy proxy.

## Considered Options

- **Keep independent**: Simulator keeps its hand-rolled model. Simpler dependency story, but the drift analysis doesn't reflect real production behavior.
- **Import training code**: Simulator imports from `final_project.pipeline` / `final_project.models` and retrains from scratch each run. Too coupled; the simulator's job is to test a *fixed* model's degradation, not to run full candidate training on startup.
- **Load joblib artifact** (chosen): Simulator loads `models/model.joblib` (with `models/best_model.joblib` as a fallback). Clean boundary — the simulator consumes the serialized model artifact that `final_project.pipeline` produces (`SimulationRunner` clones the loaded estimator for weekly retraining comparisons). The drift analysis reflects real production model behavior.
