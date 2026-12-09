# Person 4 Handoff — Drift Monitoring & Weekly Retraining Simulation

## Scope delivered

Person 4 owns the drift and simulation layer only:

- PSI monitoring for numerical/encoded features, including constant-feature and missing-rate changes.
- Synthetic covariate/concept drift injection in the weekly stream.
- Weekly feature-arrival simulation and prediction logging.
- Delayed-label release and prequential evaluation.
- Performance-decay trigger evaluation.
- Retraining orchestration with exponential sample-age weights.
- Simulation outputs and reproducibility tests.

`domain/policies.py` is included as a required dependency snapshot because `simulation.py` imports `DriftPolicy` and `RetrainingPolicy`. It is not a request to replace Person 3's file; merge only if the team version does not already provide the same public classes and signatures.

## Important correctness changes

### 1. PSI edge cases

`calculate_psi` now:

- Validates `num_bins >= 1` and `epsilon > 0`.
- Uses reference-defined quantile bins.
- Detects shifts away from a constant reference value using separate below/equal/above buckets.
- Treats missing values as an explicit bucket instead of dropping them, so missing-rate drift is measurable.

### 2. Predictions are made at feature-arrival time

Each weekly batch is scored immediately using the model version active when its features arrive. Predictions are stored in:

`data/live/predictions/week_N_predictions.csv`

When labels become available after `label_delay_weeks`, the simulator joins them to the stored predictions by `simulation_row_id`. A returning customer can appear in multiple weeks, so `customer_id` alone is not a safe row key.

This prevents retrospective rescoring of an old batch with a newer model version.

### 3. Label-drain period

The simulator processes `n_weeks` feature batches, then advances the clock for another `label_delay_weeks` to release labels for the final feature batches. With the default configuration this means 8 feature weeks plus 2 label-drain weeks, for 10 timeline rows in `drift_metrics.csv`. PSI is computed only for the 8 weeks in which new features arrive; the final rows use status `No new feature batch (label drain)`.

This is required to observe the delayed outcomes of the final batches and measure the post-retraining model on predictions actually made after the retrained model became active.

## File ownership / merge paths

Copy these files into the shared repository at the same paths:

- `src/final_project/drift.py`
- `src/final_project/simulation.py`
- `tests/test_drift_monitoring.py`
- `tests/test_simulation_unit.py`

`src/final_project/domain/policies.py` is a dependency snapshot only. Do not overwrite a teammate's newer implementation without comparing it first.

## Runtime contracts

### Required inputs

- `data/processed/X_features.csv`
- `data/processed/y_target.csv` with target column `Churn Value`
- A scikit-learn-compatible estimator artifact at `models/model.joblib` (with legacy fallback support), unless `base_model` is passed directly.
- `final_project.data.load_features_and_target` from Person 1's data module.

### Important configuration defaults

| Setting | Default |
|---|---:|
| Feature weeks | 8 |
| Drift starts | Week 5 |
| Label delay | 2 weeks |
| Reference split | 15% |
| Baseline training split | 30% |
| Streaming population | 55% |
| PSI warning | 0.10 |
| PSI alert | 0.25 |
| AUC drop trigger | 0.05 |
| Minimum labeled rows | 200 |
| Exponential sample decay | 0.85 per week old |

### Main outputs

- `data/reference/X_reference.csv`
- `data/reference/y_reference.csv`
- `data/live/features/week_N_features.csv`
- `data/live/pending/week_N_pending.csv` (removed when labels are released)
- `data/live/predictions/week_N_predictions.csv` (immutable arrival-time prediction ledger)
- `data/live/labels/week_N_labels.csv` (released truth joined to saved predictions)
- `data/drift/drift_metrics.csv`
- `models/retrained/week_N/model.joblib`
- `models/retrained/week_N/metrics.json`

`drift_metrics.csv` contains the weekly PSI metrics, labeled sample counts, frozen-model live AUC, adaptive-model prequential live AUC, retraining flag, and trigger reason.

## Run

From the repository root, in the project's supported Python environment:

```bash
churn simulate
```

Or call the runner directly:

```python
from final_project.simulation import SimulationConfig, SimulationRunner

results = SimulationRunner(config=SimulationConfig()).run()
print(results.drift_metrics)
print(results.retrained_weeks)
```

## Validation performed for this handoff

- 22 focused tests passed across `test_drift_monitoring.py`, `test_simulation_unit.py`, and `test_simulator_integration.py`.
- The real Telco processed dataset and committed production model were used for a complete simulation run.
- The run produced 8 PSI feature-week columns and 10 timeline rows (8 feature weeks + 2 label-drain weeks).
- Retraining occurred in weeks 7 and 9 under the configured performance-decay policy.
- A check confirmed that the week-5 prediction ledger exactly matches the predictions joined to the week-5 labels when those labels are released.
- The final adaptive-model live AUC was 0.8234 versus 0.8110 for the never-retrain baseline in this run. These are run-specific demonstration results, not guaranteed model performance.

## Environment caveats

The execution environment used for this handoff did not have the full project dependencies installed. The focused tests were run with package initialization bypassed to isolate the Person 4 modules because importing the package normally requires unavailable optional/runtime dependencies (`mlflow` and Google GenAI). The project declares Python `>=3.14`; the available runtime was Python 3.13.5. The committed model artifact was created with scikit-learn 1.9.1 while the available runtime had scikit-learn 1.8.0, producing an `InconsistentVersionWarning`. The simulation completed, but the team should rerun it under the repository's pinned environment before merging to the main branch.

`ruff` was not installed in the execution environment, so linting was not run.
