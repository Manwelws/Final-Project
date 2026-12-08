# System Architecture — ChurnOps (`final_project`)

Canonical architecture reference for the **Customer Churn Prediction & Automated Retraining System** (`final_project`, v0.1.0). Domain terminology is defined in [GLOSSARY.md](../GLOSSARY.md) and architectural decisions are recorded in [docs/adr/](adr/).

---

## 1. System Overview & End-to-End Data Flow

ChurnOps is a Python 3.14 `uv`-managed monolith package (`src/final_project/`) operating on the IBM Telco Customer Churn dataset (`7,043` customers):

1. **Data Foundation**: Raw Excel data (`data/raw/Telco_customer_churn.xlsx`, `7,043 × 33`) is cleaned in [cleaning_for_retraining.ipynb](../notebooks/cleaning_for_retraining.ipynb) into the authoritative processed dataset (`data/processed/X_features.csv` `7,043 × 27` numeric features with zero NaNs, `data/processed/y_target.csv`, and `data/processed/Telco_customer_churn_cleaned.csv`).
2. **Training, Tuning & Calibration**: [pipeline.py](../src/final_project/pipeline.py) performs stratified 70/10/20 splitting (`4,929` train / `705` validation / `1,409` holdout test), trains candidate estimators from [models.py](../src/final_project/models.py) or runs Optuna Bayesian optimization ([tuning.py](../src/final_project/tuning.py)) logged to `sqlite:///mlflow.db`, calibrates the Cost-Optimal Cutoff ($\tau$) on the validation split (`CostMatrix`: $C_{\text{FN}}=\$200$, $C_{\text{FP}}=\$20$), refits on train+validation (`5,634` samples), and persists `models/model.joblib` + `models/metadata.json` with SHA-256 checksums.
3. **Evaluation & Explainability**: [evaluation.py](../src/final_project/evaluation.py), [reporting.py](../src/final_project/reporting.py), and [explainability.py](../src/final_project/explainability.py) score the holdout partition, render diagnostic plots, generate `reports/evaluation_report.md`, and compute global/local SHAP attributions grouped by parent feature.
4. **Drift Monitoring & Retraining Simulation**: [simulation.py](../src/final_project/simulation.py) and [simulate_retraining.py](../notebooks/simulate_retraining.py) enforce a strictly disjoint **30/15/55** split (30% pre-simulation Week-0 baseline clone inheriting estimator class & hyperparameters from `models/model.joblib`, 15% static pre-drift reference slice in `data/reference/`, and 55% streaming population across 8 weekly batches with a 2-week label lag in `data/live/`), inject covariate + concept drift starting at week 5, evaluate unsupervised PSI ([drift.py](../src/final_project/drift.py)) and strict **prequential (test-then-train)** `Live AUC` decay against `never_retrain_auc_live`, and retrain with exponential sample decay (`0.85 ** weeks_old`) into `models/retrained/week_N/` and `data/drift/drift_metrics.csv`.
5. **Serving, Copilot & Operations**: [serving/api.py](../src/final_project/serving/api.py) exposes a FastAPI microservice (port `8000`) backed by [registry.py](../src/final_project/registry.py), [serving/adapter.py](../src/final_project/serving/adapter.py), and [copilot/](../src/final_project/copilot/__init__.py) (`POST /chat` Operations & Retention Copilot over 6 read-only tools grounded in [analytics.py](../src/final_project/analytics.py) with a fail-fast `Gemini → OpenRouter → Groq` provider chain), while [dashboard/app.py](../src/final_project/dashboard/app.py) serves a 3-view top-navigation light-mode Streamlit Operations Dashboard (port `8501`) with an `API Connected` / `Standalone` header status pill (routing `POST /predict`, `POST /explain`, and `POST /chat` via FastAPI with transparent in-process fallback), a native right-side Copilot drawer ([dashboard/copilot_drawer.py](../src/final_project/dashboard/copilot_drawer.py)), and strictly non-mutating in-memory `Simulation settings` (`Drift & retraining`) and `Train & Evaluate Candidate` (`Model benchmark`) panels. All pipeline workflows and the single-command `churn demo` dual-process launcher are unified under the `churn` / `final-project` CLI ([cli.py](../src/final_project/cli.py)).

```mermaid
flowchart TD
    RAW["Raw Excel (7,043 × 33)"] --> CLEAN["cleaning_for_retraining.ipynb"]
    CLEAN --> PROC["data/processed/ (X_features 7,043 × 27, y_target)"]

    PROC --> DATA["final_project.data"]
    DATA --> PIPE["final_project.pipeline"]
    MODELS["final_project.models (9 algorithms)"] --> TUNING["final_project.tuning (Optuna)"]
    TUNING --> MLFLOW["sqlite:///mlflow.db"]
    TUNING --> PIPE
    MODELS --> PIPE
    EVAL["final_project.evaluation"] --> PIPE

    PIPE --> ART["models/model.joblib + models/metadata.json (SHA-256)"]
    ART --> REG["final_project.registry (ModelBundle)"]
    ART --> SIM["final_project.simulation"]

    DATA --> EVAL
    REG --> EVAL
    COST["final_project.domain.cost"] --> EVAL
    EVAL --> REPORT["final_project.reporting -> reports/"]
    DATA --> EXPLAIN["final_project.explainability (SHAP)"]

    DATA --> SIM
    DRIFT["final_project.drift (PSI + decay weights)"] --> SIM
    POL["final_project.domain.policies"] --> SIM
    SIM --> SIMOUT["data/live/, data/reference/, data/drift/, models/retrained/"]

    REG --> API["final_project.serving.api (FastAPI :8000)"]
    EXPLAIN --> API
    REG --> DASH["final_project.dashboard.app (Streamlit :8501)"]
    SIMOUT --> DASH
    MLFLOW --> DASH
    CLI["final_project.cli (churn)"] --> PIPE & EVAL & EXPLAIN & SIM & API & DASH
```

---

## 2. Package Modules & Public Symbols (`src/final_project/`)

All 38 Python files under `src/final_project/` are organized by architectural layer:

### 2.1 Top-Level Facade & CLI

| Module | Role | Verified Public Symbols |
|---|---|---|
| `final_project` ([`__init__.py`](../src/final_project/__init__.py)) | Top-level package facade (`__version__ = "0.1.0"`, 57 exports in `__all__`) | `__version__`, `main`, `run_training`, `PipelineRunSummary`, `load_and_split_data`, `load_features_and_target`, `DataSplit`, `train_baseline_model`, `TrainingResult`, `get_candidate_model`, `compute_scale_pos_weight`, `evaluate_model_cv`, `ModelCVMetrics`, `benchmark_candidates`, `run_tuning_study`, `TuningResult`, `run_evaluation`, `compute_metrics_at_threshold`, `optimize_threshold`, `ThresholdMetrics`, `OptimizationResult`, `EvaluationSummary`, `EvaluationContext`, `EvaluationReport`, `run_explanation`, `group_shap_by_parent_features`, `explain_customer_instance`, `ExplanationResult`, `CustomerExplanation`, `calculate_psi`, `compute_dataset_psi`, `compute_exponential_sample_weights`, `CostMatrix`, `DriftPolicy`, `RetrainingPolicy`, `ModelMetadata`, `ModelBundle`, `RiskPrediction`, `render_evaluation_plots`, `generate_evaluation_report`, `SimulationConfig`, `SimulationRunner`, `SimulationRunResults`, `DualDriftMonitor`, `StreamingBatchEngine`, `run_simulation`, `app`, `CustomerProfileRaw`, `CustomerFeaturesVector`, `CustomerPredictionRequest`, `SinglePredictionResponse`, `BatchPredictionRequest`, `BatchPredictionResponse`, `CustomerExplainResponse`, `HealthResponse`, `encode_raw_profile`, `encode_batch_profiles` |
| `final_project.cli` ([`cli.py`](../src/final_project/cli.py)) | Unified `argparse` CLI (`churn` / `final-project`) dispatching 8 subcommands (including `demo` with `.env` loading, `/ready` readiness gate, `CHURN_API_URL` wiring, and clean dual-process teardown) | `load_dotenv_file`, `build_parser`, `main` |

### 2.2 Data, Modeling, Tuning & Training

| Module | Role | Verified Public Symbols |
|---|---|---|
| `final_project.data` ([`data.py`](../src/final_project/data.py)) | CSV loaders and stratified train/validation/test splitters | `DataSplit`, `load_features_and_target`, `load_and_split_data`, `get_stratified_split` |
| `final_project.models` ([`models.py`](../src/final_project/models.py)) | 9-algorithm candidate registry/factory, imbalance weighting, stratified CV benchmarking | `TrainingResult`, `ModelCVMetrics`, `AlgorithmSpec`, `CANDIDATE_ALGORITHM_SPECS`, `CLI_ALGORITHM_CHOICES`, `BENCHMARK_ALL_ALGORITHMS`, `SUPPORTED_ALGORITHMS_ERROR_LIST`, `normalize_algorithm_name`, `compute_scale_pos_weight`, `supports_class_weighting`, `get_candidate_model`, `train_candidate_model`, `train_baseline_model`, `evaluate_model_cv`, `benchmark_candidates` |
| `final_project.tuning` ([`tuning.py`](../src/final_project/tuning.py)) | Optuna TPE + `MedianPruner` hyperparameter optimization with nested MLflow trial logging | `TuningResult`, `run_tuning_study` |
| `final_project.pipeline` ([`pipeline.py`](../src/final_project/pipeline.py)) | End-to-end training orchestrator: split, train/tune, validation cutoff calibration, train+val refit, artifact persistence | `PipelineRunSummary`, `run_training` |

### 2.3 Domain, Evaluation, Explainability & Reporting

| Module | Role | Verified Public Symbols |
|---|---|---|
| `final_project.domain` ([`domain/__init__.py`](../src/final_project/domain/__init__.py)) | Domain subpackage export surface | `CostMatrix`, `DriftPolicy`, `RetrainingPolicy`, `RetentionConfig`, `RetentionDecision`, `RetentionPolicy`, `HIGH_RISK_THRESHOLD`, `RiskTierPlaybook`, `RISK_TIER_PLAYBOOKS`, `classify_risk`, `get_risk_playbook` |
| `final_project.domain.cost` ([`domain/cost.py`](../src/final_project/domain/cost.py)) | Asymmetric financial cost matrix (`cost_fn=200.0`, `cost_fp=20.0`), loss, savings & ROI | `CostMatrix` |
| `final_project.domain.policies` ([`domain/policies.py`](../src/final_project/domain/policies.py)) | Frozen policy rules for PSI drift alerts (`0.10` / `0.25`) and decay retraining (`0.05` AUC drop, `200` min labels, `0.85` decay) | `DriftPolicy`, `RetrainingPolicy` |
| `final_project.domain.retention` ([`domain/retention.py`](../src/final_project/domain/retention.py)) | Threshold, cost-optimal, and batch-budget-constrained retention decision policies | `RetentionConfig`, `RetentionDecision`, `RetentionPolicy` |
| `final_project.domain.risk` ([`domain/risk.py`](../src/final_project/domain/risk.py)) | Operational risk tier classifier (`Low`, `Medium`, `High` with `HIGH_RISK_THRESHOLD = 0.50`) and retention playbooks | `HIGH_RISK_THRESHOLD`, `RiskTierPlaybook`, `RISK_TIER_PLAYBOOKS`, `classify_risk`, `get_risk_playbook` |
| `final_project.evaluation` ([`evaluation.py`](../src/final_project/evaluation.py)) | Holdout metrics, cost-utility threshold optimization, metadata updating | `ThresholdMetrics`, `OptimizationResult`, `EvaluationSummary`, `EvaluationReport`, `compute_metrics_at_threshold`, `optimize_threshold`, `run_evaluation` |
| `final_project.explainability` ([`explainability.py`](../src/final_project/explainability.py)) | Global and single-customer SHAP attribution (`TreeExplainer`, linear `coef_`, perturbation fallback) and parent-feature grouping | `KNOWN_PARENTS`, `ExplanationResult`, `CustomerExplanation`, `group_shap_by_parent_features`, `extract_tree_estimator`, `get_or_create_explainer`, `run_explanation`, `explain_customer_instance` |
| `final_project.reporting` ([`reporting.py`](../src/final_project/reporting.py)) | Matplotlib diagnostic plots, Markdown evaluation reports, and structured weekly/pipeline JSON schemas | `EvaluationContext`, `WeeklyReport`, `PipelineReport`, `load_weekly_reports`, `render_evaluation_plots`, `generate_evaluation_report` |
| `final_project.analytics` ([`analytics.py`](../src/final_project/analytics.py)) | Streamlit-free holdout cohort alignment/scoring, grounded retention ROI calculator, and 5-lever Counterfactual What-If engine shared by Dashboard and Copilot | `split_model_holdout`, `calculate_confusion_at_cutoff`, `compute_holdout_financial_impact`, `align_customer_ids`, `decode_encoded_row_to_profile`, `build_scored_holdout_cohort`, `GroundedROIResult`, `compute_grounded_holdout_roi`, `WHAT_IF_LEVERS`, `CONTRACT_OPTIONS`, `YES_NO_OPTIONS`, `PAYMENT_METHOD_OPTIONS`, `SHAPShiftEntry`, `WhatIfResult`, `evaluate_what_if_scenario` |

### 2.4 Drift Detection, Simulation & Model Registry

| Module | Role | Verified Public Symbols |
|---|---|---|
| `final_project.drift` ([`drift.py`](../src/final_project/drift.py)) | Quantile-binned PSI (with Laplace smoothing) and exponential recency sample weighting | `calculate_psi`, `compute_dataset_psi`, `compute_exponential_sample_weights` |
| `final_project.simulation` ([`simulation.py`](../src/final_project/simulation.py)) | 8-week streaming batch generator, covariate/concept drift injection, 2-week label lag, dual PSI/AUC monitor, retraining runner | `SimulationConfig`, `SimulationRunResults`, `DualDriftMonitor`, `StreamingBatchEngine`, `SimulationRunner`, `run_simulation` |
| `final_project.registry` ([`registry.py`](../src/final_project/registry.py)) | Typed `ModelMetadata`, SHA-256 verification (`compute_sha256`), `ModelBundle` load/save/risk scoring, `RiskPrediction` | `compute_sha256`, `ModelMetadata`, `RiskPrediction`, `ModelBundle` |

### 2.5 Serving Microservice (`serving/`)

| Module | Role | Verified Public Symbols |
|---|---|---|
| `final_project.serving` ([`serving/__init__.py`](../src/final_project/serving/__init__.py)) | Serving subpackage export surface | `app`, `CustomerProfileRaw`, `CustomerFeaturesVector`, `CustomerPredictionRequest`, `SinglePredictionResponse`, `BatchPredictionRequest`, `BatchPredictionResponse`, `CustomerExplainResponse`, `HealthResponse`, `encode_raw_profile`, `encode_batch_profiles`, `resolve_to_dataframe`, `MODEL_FEATURE_NAMES` |
| `final_project.serving.schemas` ([`serving/schemas.py`](../src/final_project/serving/schemas.py)) | Pydantic v2 schemas (`extra="forbid"`) supporting raw CRM profiles and 27-feature numeric vectors | `CustomerProfileRaw`, `CustomerFeaturesVector`, `CustomerPredictionRequest`, `SinglePredictionResponse`, `BatchPredictionItem`, `BatchPredictionRequest`, `BatchPredictionResponse`, `DriverContribution`, `CustomerExplainResponse`, `HealthResponse` |
| `final_project.serving.adapter` ([`serving/adapter.py`](../src/final_project/serving/adapter.py)) | Encodes raw CRM profiles, vectors, or dicts into ordered 27-column numeric DataFrames | `MODEL_FEATURE_NAMES`, `encode_raw_profile`, `encode_batch_profiles`, `resolve_to_dataframe` |
| `final_project.serving.api` ([`serving/api.py`](../src/final_project/serving/api.py)) | FastAPI application (`"Customer Churn Prediction API"`, v1.0.0) with lifespan bundle loading, cached SHAP explainer, and lazy Copilot service | `MODELS_DIR`, `app`, `lifespan`, `get_model_bundle`, `get_explainer`, `get_copilot_service`, `health_check`, `ready_check`, `predict_churn`, `predict_churn_batch`, `explain_customer`, `chat_with_copilot` |

### 2.6 Operations Dashboard (`dashboard/`)

| Module | Role | Verified Public Symbols |
|---|---|---|
| `final_project.dashboard` ([`dashboard/__init__.py`](../src/final_project/dashboard/__init__.py)) | Dashboard subpackage marker | `__all__` (`["app"]`) |
| `final_project.dashboard.app` ([`dashboard/app.py`](../src/final_project/dashboard/app.py)) | Streamlit entrypoint, FastAPI health probe (`CHURN_API_URL`, default `http://127.0.0.1:8000/health`), 3-view top-navigation `st.navigation(..., position="top")` router (`Executive overview`, `Customer triage`, `Model & drift ops`) | `SRC_DIR`, `check_fastapi_health`, `main` |
| `final_project.dashboard.copilot_drawer` ([`dashboard/copilot_drawer.py`](../src/final_project/dashboard/copilot_drawer.py)) | Native right-side Streamlit Operations & Retention Copilot drawer, header toggle/provider override controls, 3×4 page-aware starter pills, and API/in-process dispatch | `DEFAULT_CUSTOMER_ID`, `PROVIDER_LABELS`, `PROVIDER_BADGE_COLORS`, `PROVIDER_OVERRIDE_OPTIONS`, `get_api_base_url`, `get_starter_prompts`, `render_copilot_drawer_body`, `open_copilot_drawer`, `render_copilot_header_controls` |
| `final_project.dashboard.state` ([`dashboard/state.py`](../src/final_project/dashboard/state.py)) | Cached Streamlit artifact/dataset/MLflow loaders, holdout cohort alignment/scoring, grounded ROI calculator, and 5-lever Counterfactual What-If engine | `ModelArtifactLoadError`, `load_clean_dataset`, `split_model_holdout`, `load_model_bundle`, `load_metadata`, `load_drift_metrics`, `load_retraining_logs`, `load_feature_psi_matrix`, `load_mlflow_runs`, `calculate_confusion_at_cutoff`, `compute_holdout_financial_impact`, `align_customer_ids`, `decode_encoded_row_to_profile`, `build_scored_holdout_cohort`, `load_scored_holdout_cohort`, `GroundedROIResult`, `compute_grounded_holdout_roi`, `WHAT_IF_LEVERS`, `CONTRACT_OPTIONS`, `YES_NO_OPTIONS`, `PAYMENT_METHOD_OPTIONS`, `SHAPShiftEntry`, `WhatIfResult`, `load_shap_explainer`, `evaluate_what_if_scenario` |
| `final_project.dashboard.styles` ([`dashboard/styles.py`](../src/final_project/dashboard/styles.py)) | Light-mode theme tokens (aligned with `.streamlit/config.toml`), Plotly layout defaults, native header & missing-model error helpers, and standardized formatters | `COLORS`, `RISK_BADGE_COLORS`, `RISK_HEX_COLORS`, `STATUS_BADGE_COLORS`, `CHART_HEIGHT_COMPACT`, `CHART_HEIGHT_WIDE`, `get_plotly_layout_defaults`, `style_plotly_figure`, `render_page_header`, `render_missing_model_error`, `format_currency_whole`, `format_monthly_charge`, `format_prob`, `format_pp_delta`, `format_auc`, `format_psi`, `format_count` |
| `final_project.dashboard.pages` ([`dashboard/pages/__init__.py`](../src/final_project/dashboard/pages/__init__.py)) | Dashboard pages subpackage marker | _(package marker only)_ |
| `final_project.dashboard.pages.kpi_overview` ([`kpi_overview.py`](../src/final_project/dashboard/pages/kpi_overview.py)) | View 1: Executive overview (holdout KPIs, contract risk concentration, grounded ROI calculator) | `generate_contract_risk_chart`, `render_kpi_overview_page` |
| `final_project.dashboard.pages.retention_triage` ([`retention_triage.py`](../src/final_project/dashboard/pages/retention_triage.py)) | View 2: Customer triage (searchable real-portfolio holdout queue, FastAPI `/predict` & `/explain` wiring with silent `Standalone` in-process fallback, probability-space SHAP attribution, 5-lever What-If simulator) | `score_customer_profile`, `explain_customer_via_api_or_local`, `evaluate_what_if_via_api_or_local`, `filter_triage_cohort`, `generate_attribution_bar_chart`, `generate_retention_recommendations`, `render_retention_triage_page` |
| `final_project.dashboard.pages.model_ops` ([`model_ops.py`](../src/final_project/dashboard/pages/model_ops.py)) | View 3: Model & drift ops hub (segmented control switching between Drift & retraining, Model benchmark, and MLflow experiments) | `render_model_ops_page` |
| `final_project.dashboard.pages.drift_monitor` ([`drift_monitor.py`](../src/final_project/dashboard/pages/drift_monitor.py)) | Model & drift ops sub-view: Drift & retraining (Week 1–8 Timeline Scrubber, non-mutating live in-memory `Simulation settings` popover, Live AUC vs PSI chart, Feature PSI heatmap, Retraining Events table) | `RETRAINING_EVENTS_COLUMNS`, `format_week_label`, `slice_drift_to_week`, `slice_psi_matrix_to_week`, `build_retraining_events_table`, `run_in_memory_simulation`, `clear_in_memory_simulation`, `generate_drift_timeline_chart`, `generate_psi_heatmap`, `generate_sample_decay_curve`, `render_drift_section`, `render_drift_monitor_page` |
| `final_project.dashboard.pages.model_diagnostics` ([`model_diagnostics.py`](../src/final_project/dashboard/pages/model_diagnostics.py)) | Model & drift ops sub-view: Model benchmark (holdout ROC, PR, cost, calibration, confusion matrix, candidate benchmarks, and non-mutating live in-memory `Train & Evaluate Candidate` comparison) | `get_candidate_benchmarks`, `get_extended_model_benchmarks`, `train_and_evaluate_candidate`, `generate_candidate_roc_overlay`, `generate_roc_curve`, `generate_pr_curve`, `generate_cost_curve`, `generate_confusion_matrix_heatmap`, `generate_calibration_curve`, `render_model_benchmark_section`, `render_model_diagnostics_page` |
| `final_project.dashboard.pages.experiment_hub` ([`experiment_hub.py`](../src/final_project/dashboard/pages/experiment_hub.py)) | Model & drift ops sub-view: MLflow experiments (Optuna trial scatter, algorithm distributions, trial ledger) | `generate_parameter_scatter`, `generate_algorithm_comparison_box`, `render_mlflow_experiments_section`, `render_experiment_hub_page` |

### 2.7 Operations & Retention Copilot (`copilot/`)

| Module | Role | Verified Public Symbols |
|---|---|---|
| `final_project.copilot` ([`copilot/__init__.py`](../src/final_project/copilot/__init__.py)) | Copilot subpackage export surface | `ChatContext`, `ChatMessage`, `ChatRequest`, `ChatResponse`, `CopilotService`, `CopilotToolbox`, `GeminiProvider`, `OpenRouterProvider`, `GroqProvider`, `LLMProvider`, `LLMToolCall`, `ProviderAttempt`, `ProviderOverride`, `ProviderTurnResult`, `ProviderUsed`, `ProviderTimeoutError`, `ProviderUnavailableError`, `SYSTEM_PROMPT`, `StructuredPayload`, `StructuredShapDrivers`, `StructuredTable`, `StructuredWhatIfDelta`, `TOOL_DEFINITIONS`, `ToolCallTrace`, `ToolDefinition`, `create_default_copilot_service`, `extract_structured_payload`, `to_gemini_function_declarations`, `to_openai_tools` |
| `final_project.copilot.schemas` ([`copilot/schemas.py`](../src/final_project/copilot/schemas.py)) | Pydantic v2 request/response and structured payload contracts for `/chat` | `ProviderOverride`, `ProviderUsed`, `ChatMessage`, `ChatContext`, `ChatRequest`, `ProviderAttempt`, `ToolCallTrace`, `StructuredTable`, `StructuredShapDrivers`, `StructuredWhatIfDelta`, `StructuredPayload`, `ChatResponse` |
| `final_project.copilot.providers` ([`copilot/providers.py`](../src/final_project/copilot/providers.py)) | Fail-fast LLM provider adapters (`Gemini 2.5 Flash` via `google-genai`, `OpenRouter` and `Groq` via `httpx`) | `ProviderUnavailableError`, `ProviderTimeoutError`, `LLMToolCall`, `ProviderTurnResult`, `LLMProvider`, `GeminiProvider`, `OpenRouterProvider`, `GroqProvider` |
| `final_project.copilot.tools` ([`copilot/tools.py`](../src/final_project/copilot/tools.py)) | 6 read-only grounded tools (`get_portfolio_summary`, `list_high_risk_customers`, `lookup_customer`, `explain_customer`, `simulate_what_if`, `get_drift_and_model_status`) and JSON Schema adapters | `ToolDefinition`, `TOOL_DEFINITIONS`, `to_gemini_function_declarations`, `to_openai_tools`, `extract_structured_payload`, `CopilotToolbox` |
| `final_project.copilot.service` ([`copilot/service.py`](../src/final_project/copilot/service.py)) | Stateless multi-turn tool-calling orchestrator with fail-fast `Gemini → OpenRouter → Groq` fallback chain | `SYSTEM_PROMPT`, `CopilotService`, `create_default_copilot_service` |

---

## 3. Verified Internal Import Dependency Graph (`final_project.*`)

High-level subsystem dependency flow across the package layers (the top-level [`__init__.py`](../src/final_project/__init__.py) facade re-exports public symbols from CLI, Core ML Pipeline, Domain/Drift/Simulation, and Serving). Exact per-module edges are listed in the table below and directly verified from Python imports in `src/final_project/`:

```mermaid
flowchart LR
    CLI["CLI (cli)"]
    CORE["Core ML Pipeline & Registry"]
    DOMAIN["Domain, Drift & Simulation"]
    SERVING["Serving (serving.*)"]
    DASH["Dashboard (dashboard.*)"]

    CLI -->|"orchestrates"| CORE
    CLI -->|"runs"| DOMAIN
    CLI -->|"serves (lazy)"| SERVING
    CORE -->|"cost & risk policies"| DOMAIN
    DOMAIN -->|"data loading"| CORE
    SERVING -->|"registry & SHAP"| CORE
    DASH -->|"pipeline, eval, SHAP, registry"| CORE
    DASH -->|"domain, drift, simulation"| DOMAIN
    DASH -->|"feature adapter"| SERVING
```

### Module-by-Module Import Edge Table

| Source Module | Direct Internal Imports (`final_project.*`) |
|---|---|
| `final_project` (`__init__.py`) | `cli`, `data`, `domain`, `drift`, `evaluation`, `explainability`, `models`, `pipeline`, `registry`, `reporting`, `serving`, `simulation`, `tuning` |
| `final_project.cli` | `data`, `evaluation`, `explainability`, `models`, `pipeline`, `serving.api` (lazy in `serve`), `simulation` |
| `final_project.pipeline` | `data`, `evaluation` (lazy `optimize_threshold`), `models`, `registry`, `tuning` |
| `final_project.tuning` | `models` |
| `final_project.evaluation` | `data`, `domain.cost`, `registry`, `reporting` |
| `final_project.reporting` | `domain.cost` |
| `final_project.explainability` | `data` |
| `final_project.registry` | `domain.risk` |
| `final_project.simulation` | `data`, `domain.policies`, `drift` |
| `final_project.domain` (`__init__.py`) | `domain.cost`, `domain.policies`, `domain.risk` |
| `final_project.serving` (`__init__.py`) | `serving.adapter`, `serving.api`, `serving.schemas` |
| `final_project.serving.api` | `copilot.schemas`, `copilot.service`, `explainability`, `registry`, `serving.adapter`, `serving.schemas` |
| `final_project.serving.adapter` | `serving.schemas` |
| `final_project.serving.schemas` | `serving.adapter` (lazy inside `CustomerFeaturesVector.validate_features_complete`) |
| `final_project.analytics` | `data`, `domain.cost`, `domain.risk`, `evaluation`, `explainability`, `registry`, `serving.adapter` |
| `final_project.copilot` (`__init__.py`) | `copilot.providers`, `copilot.schemas`, `copilot.service`, `copilot.tools` |
| `final_project.copilot.providers` | `copilot.schemas`, `copilot.tools` |
| `final_project.copilot.tools` | `analytics`, `copilot.schemas`, `domain.cost`, `domain.risk`, `explainability`, `registry` |
| `final_project.copilot.service` | `analytics`, `copilot.providers`, `copilot.schemas`, `copilot.tools`, `data`, `drift`, `explainability`, `registry` |
| `final_project.dashboard.app` | `dashboard.copilot_drawer`, `dashboard.pages.kpi_overview`, `dashboard.pages.model_ops`, `dashboard.pages.retention_triage` |
| `final_project.dashboard.copilot_drawer` | `copilot.schemas`, `copilot.service`, `copilot.tools`, `dashboard.state`, `dashboard.styles` |
| `final_project.dashboard.state` | `analytics`, `data`, `domain.cost`, `domain.risk`, `drift` (lazy in `load_feature_psi_matrix`), `evaluation`, `explainability`, `registry`, `serving.adapter` |
| `final_project.dashboard.pages.kpi_overview` | `dashboard.state`, `dashboard.styles`, `domain.cost` |
| `final_project.dashboard.pages.model_ops` | `dashboard.pages.drift_monitor`, `dashboard.pages.experiment_hub`, `dashboard.pages.model_diagnostics`, `dashboard.styles` |
| `final_project.dashboard.pages.model_diagnostics` | `dashboard.state`, `dashboard.styles`, `domain.cost`, `evaluation`, `models` |
| `final_project.dashboard.pages.drift_monitor` | `dashboard.state`, `dashboard.styles`, `domain.policies`, `simulation` |
| `final_project.dashboard.pages.retention_triage` | `analytics`, `dashboard.copilot_drawer`, `dashboard.state`, `dashboard.styles`, `domain.cost`, `domain.risk`, `explainability`, `registry`, `serving.adapter`, `serving.schemas` |
| `final_project.dashboard.pages.experiment_hub` | `dashboard.state`, `dashboard.styles` |
| **Leaf modules** (no `final_project.*` imports) | `data`, `models`, `drift`, `domain.cost`, `domain.policies`, `domain.risk`, `dashboard.styles`, `dashboard` (`__init__`), `dashboard.pages` (`__init__`) |

---

## 4. CLI Entrypoints (`churn` / `final-project`)

Defined in [`pyproject.toml`](../pyproject.toml) (`[project.scripts]`): `churn = "final_project.cli:main"` and `final-project = "final_project.cli:main"`. All 8 subcommands in [`cli.py`](../src/final_project/cli.py):

| Subcommand | Purpose | Flags & Defaults |
|---|---|---|
| `train` | Train a candidate model or run an Optuna + MLflow study | `--data-dir` (`data/processed`), `--output-dir` (`models`), `--algorithm` (`random_forest`, choices: `CLI_ALGORITHM_CHOICES`), `--balanced`, `--test-size` (`0.20`), `--val-size` (`0.10`), `--cv-folds` (`5`), `--random-state` (`42`), `--tune`, `--n-trials` (`50`), `--experiment-name` (`churn_retraining_optimization`), `--tracking-uri` (`sqlite:///mlflow.db`) |
| `benchmark` | Benchmark candidate models via Stratified CV | `--data-dir` (`data/processed`), `--cv-folds` (`5`), `--all`, `--random-state` (`42`) |
| `evaluate` | Evaluate model on holdout set, calibrate cutoff, render report & plots | `--data-dir` (`data/processed`), `--model-path` (`models/model.joblib`), `--metadata-path` (`models/metadata.json`), `--report-dir` (`reports`), `--cost-fn` (`200.0`), `--cost-fp` (`20.0`), `--test-size` (`0.20`), `--val-size` (`0.10`), `--random-state` (`42`) |
| `explain` | Generate global & local SHAP explanations and plots | `--data-dir` (`data/processed`), `--model-path` (`models/model.joblib`), `--output-dir` (`reports/figures`), `--max-samples` (`150`), `--random-state` (`42`) |
| `dashboard` | Launch the 3-view top-navigation Streamlit Operations Dashboard | `--port` (`8501`), `--host` (`0.0.0.0`), `--headless` / `--no-headless` (default `True`) |
| `serve` | Launch the FastAPI inference microservice via Uvicorn | `--port` (`8000`), `--host` (`0.0.0.0`), `--reload` (default `False`) |
| `demo` | Launch FastAPI API and Streamlit Dashboard together with `.env` loading, `/ready` readiness gate, `CHURN_API_URL` wiring, and clean dual-process teardown | `--host` (`127.0.0.1`), `--api-port` (`8000`), `--dashboard-port` (`8501`), `--ready-timeout` (`15.0`), `--headless` / `--no-headless` (default `True`) |
| `simulate` | Run multi-week streaming drift & retraining simulation | `--n-weeks` (`8`), `--data-dir` (`data/processed`), `--models-dir` (`models`), `--no-save` (default `False`), `--random-state` (`42`) |

---

## 5. FastAPI Serving Contract (`serving/api.py`)

Service title: `"Customer Churn Prediction API"` (`version="1.0.0"`). Reads artifacts from `CHURN_MODELS_DIR` (default `"models"`) via `ModelBundle.load()` during FastAPI `lifespan` or lazily via `get_model_bundle()`.

| Method & Path | Handler | Request / Response Schema | Status & Error Behavior |
|---|---|---|---|
| `GET /health` | `health_check` | `HealthResponse` (`status="healthy"`, `algorithm`, `model_algorithm`, `optimal_threshold` [falls back to `0.50` if `<= 0`], `holdout_roc_auc`, `holdout_pr_auc`, `model_timestamp`, `feature_count` [defaults to `27`]) | Always `200 OK`; does not trigger artifact reload (reports `"unloaded"` fields when `app.state.bundle` is `None`). |
| `GET /ready` | `ready_check` | `{"status": "ready", "algorithm": ..., "optimal_threshold": ...}` | `200 OK` when bundle is loaded; `503 Service Unavailable` when `app.state.bundle` is `None`. |
| `POST /predict` | `predict_churn` | `CustomerPredictionRequest` (`extra="forbid"`; accepts `profile`, `vector`, root `features` dict, 27-feature dict, or raw CRM profile fields) → `SinglePredictionResponse` (`churn_probability`, `churn_prediction`, `risk_tier`, `threshold_applied`, `model_algorithm`) | `422` on schema/adapter resolution errors; `503` if model artifact unavailable. |
| `POST /predict/batch` | `predict_churn_batch` | `BatchPredictionRequest` (`items`, `min_length=1`, `max_length=1000`; also accepts bare JSON list `[...]`) → `BatchPredictionResponse` (`predictions: list[BatchPredictionItem]`, `count`, `threshold_applied`, `model_algorithm`) | `422` on schema/adapter resolution errors; `503` if model artifact unavailable. |
| `POST /explain` | `explain_customer` | `CustomerPredictionRequest` → `CustomerExplainResponse` (`churn_probability`, `base_value`, `risk_drivers`, `protective_factors`, `top_risk_driver`, `top_protective_factor`, `attribution_method`) | `422` on input errors; `503` if model unavailable; `500` on SHAP explanation errors. |
| `POST /chat` | `chat_with_copilot` | `ChatRequest` (`message`, optional `history`, `context`, `provider_override`: `"auto" \| "gemini" \| "openrouter" \| "groq"`) → `ChatResponse` (`reply_markdown`, `provider_used`, `fallback_chain_tried`, `tool_calls`, `structured_payload`) | `200 OK` (returns `provider_used="unavailable"` when cloud LLM keys are unconfigured or providers are unreachable); `422` on schema validation errors; `503` if model or holdout artifacts are unavailable. |

---

## 6. Deployment, MLflow Tracking & CI/CD

### 6.1 Docker & Docker Compose
- **[`Dockerfile`](../Dockerfile)**: Two-stage build:
  - **Builder**: `ghcr.io/astral-sh/uv:python3.14-bookworm-slim` (digest-pinned); runs `uv sync --frozen --no-dev` with `UV_COMPILE_BYTECODE=1` and `UV_LINK_MODE=copy`.
  - **Runtime**: `python:3.14-slim-bookworm` (digest-pinned); installs `curl`, creates unprivileged group/user **`appgroup` (GID `10001`) / `appuser` (UID `10001`)**, copies `.venv/`, `src/`, `models/`, `pyproject.toml`, `README.md`, sets `CHURN_MODELS_DIR="/app/models"`, runs as `USER appuser` on port `8000` with `HEALTHCHECK` against `http://localhost:8000/health`, and starts `/app/.venv/bin/uvicorn final_project.serving.api:app --host 0.0.0.0 --port 8000`.
- **[`docker-compose.yml`](../docker-compose.yml)**: Single service **`churn-api`** (`image: churn-prediction-api:latest`, `container_name: churn_prediction_service`), exposing `8000:8000`, `CHURN_MODELS_DIR=/app/models`, read-only bind mount `./models:/app/models:ro`, `restart: unless-stopped`, and healthcheck probing `http://localhost:8000/health`.
- **[`.dockerignore`](../.dockerignore)**: Excludes `.git`, `.venv`, `__pycache__`, `*.pyc`, `.pytest_cache`, `mlruns`, `data/live`, `data/raw`, `notebooks`, `reports`, `.DS_Store`, `mlflow.db`, `models/retrained/`.

### 6.2 MLflow Experiment Tracking
- Default tracking URI across `cli.py`, `pipeline.py`, `tuning.py`, `dashboard/state.py`, and `dashboard/pages/experiment_hub.py`: **`sqlite:///mlflow.db`**.
- Default experiment name: **`churn_retraining_optimization`** (Optuna trials are logged as nested runs named `trial_{trial.number}_{algorithm}`).
- `dashboard/state.py` (`load_mlflow_runs`) falls back to `file:./mlruns` only if `mlflow.db` is missing and a local `mlruns/` directory exists.

### 6.3 GitHub Actions CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml))
Triggered on `push` and `pull_request` targeting `master`. Single job `test-and-build` on `ubuntu-latest` (`uv` + Python 3.14):
1. `uv sync --frozen`
2. `uv run ruff check .` (rules `E4`, `E7`, `E9`, `F` in `pyproject.toml`)
3. `uv run pytest -q` (`277` hermetic tests across `27` `tests/test_*.py` files, including `tests/test_demo_readiness.py`)
4. `docker build -t churnops:ci .`

---

## 7. Subsystem Ownership (6-Person Team Model)

Each subsystem has a single accountable owner with clear interface boundaries:

| Role | Subsystem | Owned Modules & Artifacts | Key Upstream / Downstream Contracts |
|---|---|---|---|
| **Person 1 — Data Engineer** | Data cleaning, schema validation & splitting | `notebooks/cleaning_for_retraining.ipynb`, `src/final_project/data.py`, `data/raw/`, `data/processed/` | Delivers `DataSplit`, 27-feature column contract, and `load_features_and_target()` / `load_and_split_data()`. |
| **Person 2 — ML Engineer** | Candidate models, Optuna tuning & training orchestration | `src/final_project/models.py`, `src/final_project/tuning.py`, `src/final_project/pipeline.py`, `sqlite:///mlflow.db` | Consumes `DataSplit`; produces `models/model.joblib`, `models/metadata.json`, and `PipelineRunSummary`. |
| **Person 3 — Domain & Explainability Lead** | Cost matrix, retention policy, holdout evaluation, SHAP & reporting | `src/final_project/domain/` (`cost.py`, `policies.py`, `retention.py`, `risk.py`), `evaluation.py`, `explainability.py`, `reporting.py`, `reports/` | Provides `CostMatrix`, `DriftPolicy`, `RetrainingPolicy`, `RetentionPolicy`, `classify_risk`, `optimize_threshold()`, `explain_customer_instance()`, `WeeklyReport`, `PipelineReport`, and `EvaluationReport`. |
| **Person 4 — Drift & Simulation Specialist** | PSI monitoring, sample decay & weekly simulator | `src/final_project/drift.py`, `src/final_project/simulation.py`, `notebooks/simulate_retraining.py`, `data/live/`, `data/reference/`, `data/drift/`, `models/retrained/` | Consumes production model artifact (`ADR 0001`), `DriftPolicy`, `RetrainingPolicy`; outputs `drift_metrics.csv` and `SimulationRunResults`. |
| **Person 5 — MLOps & Serving Engineer** | Model registry, FastAPI microservice, Copilot backend, Docker & CI | `src/final_project/registry.py`, `src/final_project/serving/` (`schemas.py`, `adapter.py`, `api.py`), `src/final_project/copilot/` (`schemas.py`, `providers.py`, `tools.py`, `service.py`), `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | Owns `ModelBundle` SHA-256 verification, 6 REST endpoints (including `POST /chat` Operations & Retention Copilot), single-service containerization (`churn-api` / UID `10001`), and CI gates. |
| **Person 6 — Dashboard & Integration Lead** | Streamlit UI, shared analytics, unified CLI, package facade & architecture docs | `src/final_project/cli.py`, `src/final_project/__init__.py`, `src/final_project/analytics.py`, `src/final_project/dashboard/` (`app.py`, `copilot_drawer.py`, `state.py`, `styles.py`, `pages/*`), `docs/architecture.md`, `GLOSSARY.md`, `AGENTS.md` | Wires all 8 CLI subcommands, the 3-view top-navigation dashboard (`Executive overview`, `Customer triage`, `Model & drift ops`) with the right-side Copilot drawer, and maintains end-to-end integration tests. |
