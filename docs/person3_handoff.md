# Person 3 Handoff: Business Logic and Explainability

This document covers the Person 3 scope: cost economics, retention decision policies, risk
tiers, structured reporting schemas, and SHAP explainability. It is written to be read
alongside `docs/architecture.md` and the existing evaluation report.

## Delivered components

### `src/final_project/domain/cost.py`

The public `CostMatrix(cost_fn=200.0, cost_fp=20.0)` contract and all original methods are
unchanged. New opt-in fields and helpers express retention economics:

- `cost_tp`, `cost_tn` — confusion-matrix costs for correct outreach and correct non-action.
- `retention_offer_cost` — gross offer cost; defaults to `cost_fp`.
- `saved_customer_value` — value of a retained churner; defaults to `cost_fn`.
- `offer_cost`, `saved_value` — resolved values with the legacy fallbacks.
- `validate_costs()` — explicit finite/non-negative validation.
- `expected_cost(...)`, `expected_benefit(...)`, `expected_loss(...)` — per-customer economics.
- `cost_optimal_threshold(...)` — delegates to Person 2's `evaluation.optimize_threshold()`.

Threshold search is **not** duplicated in the cost module. Person 2 remains the owner of
`evaluation.py` and threshold calibration.

### `src/final_project/domain/retention.py`

New module with:

- `RetentionConfig` — decision threshold, cost matrix, and optional per-batch budget.
- `RetentionDecision` — customer id, probability, risk category, action, expected cost,
  expected benefit, and a human-readable reason.
- `RetentionPolicy` — three decision modes:
  - `threshold_decision(...)` uses the configured probability cutoff.
  - `cost_optimal_decision(...)` uses positive expected benefit.
  - `budget_constrained_decisions(...)` ranks eligible customers by expected benefit and
    allocates at most the configured budget. Output preserves input order.

The budget is a **count of offers per scored batch**, not a dollar cap. Scores can be
`(customer_id, probability)` tuples or mappings using `customer_id`/`CustomerID` and
`probability`/`churn_probability`.

### `src/final_project/domain/risk.py`

`HIGH_RISK_THRESHOLD` remains `0.50`. `classify_risk(...)` now clamps the effective high-risk
boundary to `max(high_risk_threshold, decision_threshold)` by default, so a customer below the
outreach cutoff is never labelled `High`. The function accepts:

- `high_risk_threshold` — optional explicit high-risk boundary.
- `clamp_high_to_decision_threshold` — defaults to `True`; pass `False` to restore the
  original legacy band behaviour for callers that depend on it.

Production behavior at the committed cutoff (`0.10`) is unchanged. Retention decisions use the
clamped tiers explicitly, and the dashboard gauge now reflects the same consistent tiers.

### `src/final_project/reporting.py`

New self-describing report schemas built on the existing simulator artifacts:

- `WeeklyReport` — one row from `data/drift/drift_metrics.csv`, optionally enriched from
  `models/retrained/week_N/metrics.json`.
- `PipelineReport` — model metadata plus the full weekly monitoring trail.
- `load_weekly_reports(...)` — reads the CSV and merges per-week retraining metrics.
- `PipelineReport.from_artifacts(...)` — assembles a report from committed metadata and
  simulator outputs.

Both schemas expose `schema_version`, `generated_at`, `to_dict()`, `to_json()`, and
`from_dict()`/`from_json()` round-tripping. Existing `EvaluationContext`,
`render_evaluation_plots`, and `generate_evaluation_report` contracts are unchanged.

### `src/final_project/explainability.py`

Existing protected functions and the `CustomerExplanation` fields remain available. Targeted
additions:

- `top_k` keyword on `explain_customer_instance(...)` caps the returned risk drivers and
  protective factors while keeping all `raw_shap_values`.
- `plain_language_drivers` on `CustomerExplanation` gives readable sentences for the returned
  drivers.
- Positive-class index is resolved from `classes_` instead of assuming column `1`.
- Feature-name and model input-width validation produces clear errors before SHAP or
  prediction calls.
- The model-agnostic fallback uses the resolved positive-class column.
- Redundant broad exception tuples were simplified while preserving the fallback behaviour.

## Real examples

The following files were generated from the committed `models/model.joblib`,
`models/metadata.json`, and `data/drift/drift_metrics.csv`:

- `reports/examples/customer_explanation.json` — local SHAP explanation for the highest-risk
  row in `data/processed/X_features.csv`.
- `reports/examples/retention_decisions.json` — budget-constrained decisions for the first 25
  scored rows using the production cutoff (`0.10`) and a budget of five offers.
- `reports/examples/pipeline_report.json` — pipeline metadata plus all eight weekly reports,
  including merged retraining metrics for weeks 3, 5, and 7.

These are examples, not fixtures. Regenerate them after retraining or replacing the model.

## Integration notes

### Person 4 / simulator and drift ownership

Use `PipelineReport.from_artifacts(...)` to produce a pipeline report instead of building a
second weekly schema. The expected paths are:

- metadata: `models/metadata.json`
- weekly metrics: `data/drift/drift_metrics.csv`
- retrain metrics: `models/retrained/`

The schema intentionally does not write new report files by itself; the caller chooses the
output location.

### Person 5 / serving and dashboard

- `RetentionPolicy.budget_constrained_decisions(...)` can feed triage queues; the budget is an
  offer count.
- `classify_risk(...)` uses clamped tiers by default, keeping labels consistent when a future
  threshold exceeds `0.50`. Pass `clamp_high_to_decision_threshold=False` for legacy bands.
- `explain_customer_instance(..., top_k=5)` is suitable for API or UI summaries; use the full
  `raw_shap_values` when a complete audit trail is needed.
- The dashboard's gauge intentionally keeps the legacy risk bands.

## Verification

From the project root:

```bash
uv run pytest -q
uv run ruff check .
```

Current local result: all tests pass and Ruff reports no issues. The suite includes coverage
for cost economics, retention modes, risk tiers, report schemas and JSON round-trips, and SHAP
top-k/validation behaviour.

## Assumptions and open decisions

- Cost-optimal threshold computation remains in Person 2's `evaluation.py`.
- The weekly report schema wraps existing artifacts; it does not introduce a new required
  output file.
- The retention budget is a per-batch offer count. A dollar-budget policy would need a new
  configuration field and is not implemented.
- Offer and saved-customer values default to `cost_fp` and `cost_fn` respectively, preserving
  current economics while allowing explicit overrides.
