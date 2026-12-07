# ⚡ ChurnOps: Production Customer Churn Prediction & Automated Retraining System

[![Python 3.14+](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/downloads/)
[![Package Manager: uv](https://img.shields.io/badge/managed%20by-uv-purple.svg)](https://github.com/astral-sh/uv)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B.svg)](https://streamlit.io)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2.svg)](https://mlflow.org)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com)
[![Test Suite](https://img.shields.io/badge/tests-277%2F277%20passing-brightgreen.svg)](tests/)

An enterprise-grade, closed-loop machine learning engineering system designed to detect telecom customer churn, optimize financial intervention economics, explain predictions to frontline retention specialists in real time, and continuously retrain models under covariate and concept drift.

Developed as **Project 1** for the **DEPI Machine Learning Engineering Track**.

---

## 🎯 Executive Summary & Business Economics

In subscription-based telecommunications, customer acquisition costs 5–7× more than retention. Undetected churn causes substantial financial bleeding, while untargeted retention incentives waste capital on non-churners.

ChurnOps bridges advanced data science modeling and executive financial decisioning through a calibrated **Cost-Utility Matrix**:
- **Cost of Missed Churner ($C_{\text{FN}}$)**: **$200.00** (lost future customer lifetime value).
- **Cost of Retention Incentive ($C_{\text{FP}}$)**: **$20.00** (targeted discount or service upgrade).
- **Optimal Decision Cutoff**: **`0.10`** (vs standard default `0.50`).

### 💰 Business Impact on Holdout Portfolio (1,409 Customers)

| Metric | Standard Baseline (Cutoff 0.50) | ChurnOps Optimized (Cutoff 0.10) | Business Advantage |
|---|---|---|---|
| **Holdout Churn Recall** | 54.82% (205 / 374 captured) | **94.12%** (352 / 374 captured) | **+39.30% more churners saved** |
| **Undetected Churners (FN)** | 169 missed | **22 missed** | **87.0% reduction in missed churn** |
| **Financial Loss** | $36,100.00 | **$14,900.00** | **$21,200.00 Net Savings** |
| **Business Cost Reduction** | Baseline | **-58.7%** | **Maximized Net Portfolio ROI** |

---

## 📐 Architecture & Engineering Diagrams

The system architecture, data flows, execution sequences, state machines, and deployment topologies specified in the engineering plan are modeled below in native Mermaid format:

### Figure 1: High-Level System Architecture & 4-Stage Layered Component Topology

```mermaid
flowchart LR
    subgraph DataLayer["1. DATA LAYER"]
        RAW["Raw Telco Excel\n(7,043 rows × 33 cols, .xlsx)"]
        NOTEBOOK["Cleaning Pipeline\n(cleaning_for_retraining.ipynb)"]
        CLEAN["Cleaned Dataset\n(X_features: 7043×27, y_target)"]
        STREAM["Reference & Live Stream\n(Baseline Holdout & Weeks 1–8)"]
        RAW --> NOTEBOOK --> CLEAN --> STREAM
    end

    subgraph TrainLayer["2. TRAINING & EVALUATION LAYER"]
        FACTORY["Candidate Model Factory\n(RF, LightGBM, XGBoost, MLP, LR, KNN, Stacking, Voting)"]
        WEIGHTS["Imbalance Strategy\n(Native Class Weights / pos_wt)"]
        OPTUNA["Bayesian Optimization\n(Optuna TPE + MedianPruner)"]
        MLFLOW[("MLflow Tracking Hub\nsqlite:///mlflow.db")]
        EVAL["Cost-Utility Evaluation\n(C_FN=$200, C_FP=$20 -> Cutoff 0.10)"]
        SHAP["SHAP Explainability\n(Parent Domain Aggregation)"]

        FACTORY --> WEIGHTS --> OPTUNA
        OPTUNA <--> MLFLOW
        OPTUNA --> EVAL --> SHAP
    end

    subgraph ServingLayer["3. SERVING & DEPLOYMENT LAYER"]
        REGISTRY[("Model Artifact Registry\nmodels/model.joblib\nmodels/metadata.json")]
        API["FastAPI REST Microservice\n(:8000 /health, /ready, /predict, /predict/batch, /explain, /chat)"]
        DOCKER["Docker Containerization\n(python:3.14-slim, Non-Root appuser UID 10001)"]

        REGISTRY --> API --> DOCKER
    end

    subgraph OpsLayer["4. MLOps & BI RETRAINING LOOP (ADR 0001)"]
        DASH["Streamlit Operations Dashboard\n(:8501 3-View Top-Nav Workspace)"]
        DRIFT["Unsupervised PSI Monitor\n(Weekly Feature Population Shift)"]
        DECAY["Supervised Decay Trigger\n(Rolling 2-Week Live AUC Drop > 0.05)"]
        SIM["Closed-Loop Retraining Engine\n(Exponential Decay Weight: 0.85^weeks)"]
        RETRAINED[("Retrained Checkpoints & Logs\nmodels/retrained/week_N/\ndata/drift/drift_metrics.csv")]

        DRIFT --> SIM
        DECAY --> SIM
        SIM --> RETRAINED
    end

    CLEAN --> FACTORY
    EVAL --> REGISTRY
    STREAM --> DRIFT
    STREAM --> DECAY
    REGISTRY --> DASH
    REGISTRY -.->|prior model| SIM
    API -.->|live frontline scoring| DASH

    style DataLayer fill:#0B1120,stroke:#3B82F6,color:#F9FAFB
    style TrainLayer fill:#064E3B,stroke:#10B981,color:#F9FAFB
    style ServingLayer fill:#4C1D95,stroke:#8B5CF6,color:#F9FAFB
    style OpsLayer fill:#1E1B4B,stroke:#EC4899,color:#F9FAFB
```

---

### Figure 2: System Actor & Use Case Model Across Roles

```mermaid
flowchart LR
    subgraph OperationalActors["Operational Actors"]
        CLIENT["Client App / Webhook"]
        FRONT["Frontline Retention Agent"]
        SCHED["Weekly Scheduler / CI"]
    end

    subgraph SystemBoundary["ChurnOps Prediction & Retraining System Boundary"]
        UC1["Predict Churn Risk (Single Customer)\n[POST /predict]"]
        UC2["Batch Score Customers\n[POST /predict/batch]"]
        UC3["Explain Prediction (SHAP Triage)\n[POST /explain]"]
        UC4["Benchmark Candidate Models\n[churn benchmark]"]
        UC5["Tune Hyperparameters (Optuna + MLflow)\n[churn train --tune]"]
        UC6["Evaluate Model & Optimize Threshold\n[churn evaluate (cutoff 0.10)]"]
        UC7["Monitor Covariate Drift (PSI)\n[Unsupervised Live Monitor]"]
        UC8["Detect Performance Decay & Retrain\n[ADR 0001 Retraining Simulator]"]
        UC9["View Executive KPIs & Financial ROI\n[Streamlit Operations Dashboard]"]
    end

    subgraph AnalyticalActors["Analytical & Engineering Actors"]
        DS["Data Scientist / ML Engineer"]
        EXEC["Business Analyst / Executive"]
    end

    CLIENT --> UC1
    CLIENT --> UC3
    SCHED --> UC2
    SCHED --> UC7
    SCHED --> UC8
    FRONT --> UC1
    FRONT --> UC3
    FRONT --> UC9

    DS --> UC4
    DS --> UC5
    DS --> UC6
    DS --> UC8
    EXEC --> UC6
    EXEC --> UC9

    style OperationalActors fill:#0B1120,stroke:#3B82F6,color:#F9FAFB
    style SystemBoundary fill:#111827,stroke:#6B7280,color:#F9FAFB
    style AnalyticalActors fill:#064E3B,stroke:#10B981,color:#F9FAFB
```

---

### Figure 3: End-to-End Data Processing, Splitting & Benchmarking Pipeline

```mermaid
flowchart LR
    subgraph Stage1["1. Source"]
        RAW["Telco Customer Churn\nRaw Dataset\n(7,043 × 33, .xlsx)"]
    end

    subgraph Stage2["2. Processing"]
        CLEAN_STEP["Cleaning & Imputation\nDrop Leakage IDs\nOne-Hot Encode Categoricals"]
        FEAT["X_features.csv\n(7,043 × 27 numeric, 0 NaNs)"]
        TARG["y_target.csv\n(5,174 retain / 1,869 churn)"]
        RAW --> CLEAN_STEP --> FEAT & TARG
    end

    subgraph Stage3["3. Split & Weight"]
        SPLIT["Stratified 70/10/20 Split\n(4,929 Train / 705 Val / 1,409 Test)\nTrain+Val Refit (80%)"]
        PROD_WEIGHT["[PRODUCTION]\nNative Algorithmic Class Weights\n(balanced / scale_pos_weight)"]
        FEAT & TARG --> SPLIT
        SPLIT ==> PROD_WEIGHT
    end

    subgraph Stage4["4. Model Suite"]
        STACK["Stacking Ensemble\n(ROC-AUC: 0.8629 ± 0.0117)"]
        VOTING["Soft Voting Ensemble\n(ROC-AUC: 0.8615 ± 0.0108)"]
        LGBM["LightGBM\n(ROC-AUC: 0.8528 ± 0.0104)"]
        RF["Random Forest\n(ROC-AUC: 0.8474 ± 0.0107)"]
        XGB["XGBoost\n(ROC-AUC: 0.8382 ± 0.0120)"]
        KNN["K-Nearest Neighbors\n(ROC-AUC: 0.8329 ± 0.0088)"]
        PROD_WEIGHT --> STACK & VOTING & LGBM & RF & XGB & KNN
    end

    subgraph Stage5["5. Outputs"]
        ARTIFACT["Production Model Artifact\nmodels/model.joblib\nmodels/metadata.json (Cutoff: 0.10)"]
        EVAL_REPORTS["Holdout Evaluation & SHAP Reports\n(5 Diagnostic Curves & 6 SHAP Plots)"]
        MLFLOW_RUNS[("MLflow Tracking Hub\nsqlite:///mlflow.db")]
        STACK & VOTING & LGBM & RF & XGB & KNN --> ARTIFACT & EVAL_REPORTS & MLFLOW_RUNS
    end

    style Stage1 fill:#0B1120,stroke:#3B82F6,color:#F9FAFB
    style Stage2 fill:#111827,stroke:#6B7280,color:#F9FAFB
    style Stage3 fill:#064E3B,stroke:#10B981,color:#F9FAFB
    style Stage4 fill:#1E1B4B,stroke:#6366F1,color:#F9FAFB
    style Stage5 fill:#4C1D95,stroke:#8B5CF6,color:#F9FAFB
```

---

### Figure 4: Exploratory Data Analysis (EDA) 8-Stage Execution Flow & Validation Pipeline

```mermaid
flowchart LR
    subgraph Row1["Row 1: Exploration, Profiling & Collinearity Audit"]
        S1["1. Load Dataset\n7,043 × 33 raw (.xlsx)\nInspect dtypes & nulls"]
        S2["2. Target Balance\n5,174 Retained (73.5%)\n1,869 Churned (26.5%)\n2.77:1 Imbalance Ratio"]
        S3["3. Feature Distributions\n27 numeric features\nHistograms & KDEs\nStratified by churn"]
        S4["4. Correlations\nFull matrix heatmap\nTop-10 correlation pairs\nCollinearity audit"]
        S1 --> S2 --> S3 --> S4
    end

    subgraph Row2["Row 2: Cohorts, Imbalance Strategy & Artifact Export"]
        S5["5. Bivariate Cohorts\nChurn by Contract\nTenure & Internet tier\nCohort retention curves"]
        S6["6. Imbalance Strategy Audit\nNative Class Weighting\nPreserves sparse one-hot\ncategorical integrity"]
        S7["7. Statistical Tests\nPoint-Biserial (continuous)\nChi-Square (categorical)\nFeature ranking p < 0.001"]
        S8["8. Export Artifacts\nX_features.csv (7,043 × 27)\ny_target.csv (0 NaNs)\nSaved to data/processed/"]
        S5 --> S6 --> S7 --> S8
    end

    S4 ==>|Serpentine Flow| S5

    style Row1 fill:#0B1120,stroke:#3B82F6,color:#F9FAFB
    style Row2 fill:#064E3B,stroke:#10B981,color:#F9FAFB
```

---

### Figure 5: Dual-Strategy Benchmark, Optuna Bayesian Tuning & MLflow Logging Sequence

```mermaid
sequenceDiagram
    autonumber
    actor DS as Data Scientist / CLI
    participant DL as DataLoader (final_project.data)
    participant TP as TrainPipeline (final_project.pipeline)
    participant TUNER as Optuna Tuner (final_project.tuning)
    participant MLF as MLflow Store (sqlite:///mlflow.db)
    participant EV as Evaluator (final_project.evaluation)
    participant SHAP as Explainer (final_project.explainability)
    participant REG as ModelRegistry (final_project.registry)

    DS->>DL: 1. load_and_split_data(features_path, target_path, test_size=0.20, val_size=0.10)
    DL-->>DS: DataSplit(X_train=4,929, X_val=705, X_test=1,409)

    rect rgb(6, 78, 59)
        Note over DS,REG: Strategy: Native Class Weights + Optuna Bayesian Optimization [PRODUCTION]
        DS->>TP: 2. run_training(data_dir, output_dir, tune=True, n_trials=50, test_size=0.20, val_size=0.10)
        TP->>TUNER: run_tuning_study(X_train, y_train, n_trials=50, cv_folds=5)
        loop 50 Bayesian Trials
            TUNER->>TUNER: sample hyperparameters (TPESampler)
            TUNER->>MLF: log_params(params), log_metrics(...), set_tag(...)
            opt Intermediate validation below threshold
                TUNER->>TUNER: prune trial early (MedianPruner)
                TUNER->>MLF: set_tag("status", "PRUNED")
            end
        end
        TUNER-->>TP: TuningResult(best_model, best_algorithm, best_roc_auc)
        TP->>EV: 3. optimize_threshold(y_val, y_val_probs) + refit on train+val (5,634)
        TP->>REG: 4. joblib.dump + compute_sha256 + ModelMetadata.save("models/metadata.json")
        DS->>EV: 5. run_evaluation(data_dir, model_path, metadata_path, report_dir)
        EV-->>DS: EvaluationSummary + evaluation_report.md & diagnostic plots (Cutoff 0.10: $21,200 savings)
        DS->>SHAP: 6. run_explanation(data_dir, model_path, output_dir="reports/figures")
        SHAP-->>DS: SHAP plots saved to reports/figures/
    end
```

---

### Figure 6: Data, Training, Evaluation, Explainability & Model Registry Class Architecture (UML)

```mermaid
classDiagram
    class DataLoader {
        +load_features_and_target(data_dir: Path) tuple[DataFrame, Series]
        +get_stratified_split(X: DataFrame, y: Series, test_size: float, random_state: int) tuple
        +load_and_split_data(features_path, target_path, test_size, val_size, random_state) DataSplit
    }

    class CandidateFactory {
        +get_candidate_model(name: str, balanced: bool, scale_pos_weight: float, random_state: int) BaseEstimator
        +train_candidate_model(X_train, y_train, algorithm, balanced, cv_folds, random_state) TrainingResult
        +benchmark_candidates(X: DataFrame, y: Series, algorithms: list[str], cv_folds: int, random_state: int) DataFrame
    }

    class TuningAndPipeline {
        +run_tuning_study(X_train, y_train, n_trials: int, cv_folds: int) TuningResult
        +run_training(data_dir, output_dir, algorithm, balanced, tune, n_trials) PipelineRunSummary
    }

    class ModelMetadata {
        +timestamp: str
        +algorithm: str
        +balanced: bool
        +optimal_threshold: float
        +cost_savings: float
        +holdout_roc_auc: float
        +holdout_pr_auc: float
        +features: list[str]
        +model_sha256: str
        +load(path: Path) ModelMetadata
        +save(path: Path) None
    }

    class ModelBundle {
        +model: Any
        +metadata: ModelMetadata
        +load(model_dir: Path) ModelBundle
        +save(model_dir: Path) None
        +predict_risk(X: DataFrame) RiskPrediction
        +predict_proba(X: DataFrame) ndarray
        +predict(X: DataFrame) ndarray
    }

    class CostMatrix {
        +cost_fn: float = 200.0
        +cost_fp: float = 20.0
        +compute_loss(fn: int, fp: int) float
    }

    class Evaluator {
        +compute_metrics_at_threshold(y_true, y_probs, threshold, cost_fn, cost_fp) ThresholdMetrics
        +optimize_threshold(y_true, y_probs, cost_fn, cost_fp) OptimizationResult
        +run_evaluation(data_dir, model_path, metadata_path, report_dir) EvaluationSummary
        +render_evaluation_plots(y_true, y_probs, opt_result, roc_auc, pr_auc, brier_score, figures_dir) list[str]
        +generate_evaluation_report(summary_data, opt_result, report_file) None
    }

    class SHAPExplainer {
        +explain_customer_instance(model, customer_features, feature_names, explainer) CustomerExplanation
        +group_shap_by_parent_features(shap_values, feature_names) DataFrame
        +run_explanation(data_dir, model_path, output_dir, max_samples) ExplanationResult
    }

    class DriftMonitor {
        +calculate_psi(reference: ndarray, current: ndarray, num_bins: int) float
        +compute_dataset_psi(reference_df: DataFrame, current_df: DataFrame) dict
        +compute_exponential_sample_weights(current_week: int, available_weeks: ndarray, decay_rate: float) ndarray
        +StreamingBatchEngine
        +SimulationRunner
    }

    class ServingService {
        +app: FastAPI
        +health_check() HealthResponse
        +ready_check() dict
        +predict_churn(request: CustomerPredictionRequest) SinglePredictionResponse
        +predict_churn_batch(request: BatchPredictionRequest) BatchPredictionResponse
        +explain_customer(request: CustomerPredictionRequest) CustomerExplainResponse
    }

    class DashboardRouter {
        +main()
        +render_kpi_overview_page()
        +render_model_diagnostics_page()
        +render_drift_monitor_page()
        +render_retention_triage_page()
        +render_experiment_hub_page()
    }

    DataLoader --> CandidateFactory : provides training splits
    CandidateFactory --> TuningAndPipeline : candidate estimators
    TuningAndPipeline --> ModelBundle : packages best model
    ModelBundle *-- ModelMetadata : contains typed metadata
    ModelBundle --> Evaluator : scored on holdout
    CostMatrix --> Evaluator : optimizes cutoff
    ModelBundle --> SHAPExplainer : explains predictions
    ModelBundle --> DriftMonitor : monitors live drift
    ModelBundle --> ServingService : serves REST requests
    ModelBundle --> DashboardRouter : visualizes system state
```

---

### Figure 7: Closed-Loop Retraining Decision State Machine (ADR 0001 Verified)

```mermaid
stateDiagram-v2
    [*] --> UnlabeledBatchArrival: Week N Features Stream Arrives

    state UnlabeledBatchArrival {
        [*] --> IngestWeeklyFeatures
        IngestWeeklyFeatures --> ComputeWeeklyPSI: Against Static Reference (data/reference/)
    }

    UnlabeledBatchArrival --> UnsupervisedDriftGate

    state UnsupervisedDriftGate {
        [*] --> EvaluatePSI
        EvaluatePSI --> PSI_Stable: PSI < 0.10 (Routine)
        EvaluatePSI --> PSI_Moderate: 0.10 <= PSI < 0.25 (Warning)
        EvaluatePSI --> PSI_Significant: PSI >= 0.25 (Significant Shift Alert)
    }

    UnsupervisedDriftGate --> PendingLabelQueue: Wait 2-Week Operational Label Lag

    state PendingLabelQueue {
        [*] --> HoldInPending: data/live/pending/
        HoldInPending --> ReleaseLabels: Week N+2 Arrives (Churn Labels Confirmed)
    }

    PendingLabelQueue --> SupervisedPerformanceGate: Evaluate Live Rolling AUC

    state SupervisedPerformanceGate {
        [*] --> ComputeLiveAUC: Rolling 2-Week Window
        ComputeLiveAUC --> PerformanceHealthy: live_auc >= best_auc - 0.05
        ComputeLiveAUC --> PerformanceDecay: live_auc < best_auc - 0.05 (Retrain Triggered!)
    }

    PerformanceHealthy --> LogMetricsToDriftCSV: Log to data/drift/drift_metrics.csv
    PerformanceDecay --> RetrainingEngine: Initiate Automated Retraining Execution

    state RetrainingEngine {
        [*] --> ApplyExponentialWeighting: w = 0.85^(weeks_old)
        ApplyExponentialWeighting --> FitCandidatePipeline: Fit Production Model with Sample Weights
        FitCandidatePipeline --> ExportRetrainedArtifacts: Export to models/retrained/week_N/
    }

    RetrainingEngine --> LogMetricsToDriftCSV: Update best_recent_auc benchmark
    LogMetricsToDriftCSV --> [*]: Ready for Week N+1 Batch
```

---

### Figure 8: FastAPI Request Validation, Prediction, Real-Time SHAP Attribution & Health Check Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Client as Client / Frontline App / Browser
    participant API as FastAPI Router (serving/api.py)
    participant VAL as Pydantic v2 Validator (serving/schemas.py)
    participant ADP as Adapter (serving/adapter.py)
    participant BND as ModelBundle (models/model.joblib)
    participant SHAP as TreeExplainer (explainability.py)

    Note over Client,SHAP: 1. Health & Readiness Verification
    Client->>API: GET /health
    API->>BND: verify model loaded & inspect optimal threshold
    API-->>Client: 200 OK {"status": "healthy", "algorithm": "RandomForestClassifier", "model_algorithm": "RandomForestClassifier", "optimal_threshold": 0.1, "holdout_roc_auc": 0.8435725541863649, "holdout_pr_auc": 0.6442233618907703, "model_timestamp": "2026-11-27T08:00:34.519657+00:00", "feature_count": 27}

    Client->>API: GET /ready
    API->>BND: verify SHA-256 artifact integrity & bundle readiness
    API-->>Client: 200 OK {"status": "ready", "algorithm": "RandomForestClassifier", "optimal_threshold": 0.1}

    Note over Client,SHAP: 2. Single Customer Scoring & Decisioning
    Client->>API: POST /predict {"Contract": "Month-to-month", "Monthly Charges": 89.5, ...}
    API->>VAL: validate input schema (CustomerProfileRaw / Vector)
    alt Validation Error
        VAL-->>API: 422 Unprocessable Entity (Missing/Invalid fields)
        API-->>Client: 422 Response with validation error breakdown
    else Schema Valid
        API->>ADP: encode_raw_profile(profile) -> 1x27 numeric DataFrame
        ADP-->>API: encoded_df
        API->>BND: bundle.predict_risk(encoded_df)
        BND-->>API: RiskPrediction(prob=0.89, pred=1, tier="High", threshold=0.1)
        API-->>Client: 200 OK {"churn_probability": 0.89, "churn_prediction": 1, "risk_tier": "High", "threshold_applied": 0.1, "model_algorithm": "RandomForestClassifier"}
    end

    Note over Client,SHAP: 3. Real-Time Frontline Retention SHAP Triage
    Client->>API: POST /explain {"profile": {...}}
    API->>ADP: encode_raw_profile(profile)
    ADP-->>API: encoded_df
    API->>SHAP: explain_customer_instance(bundle.model, encoded_df)
    SHAP->>SHAP: compute TreeExplainer SHAP values & group one-hot features to parent domains
    SHAP-->>API: CustomerExplanation(churn_probability, base_value, risk_drivers, protective_factors)
    API-->>Client: 200 OK {"churn_probability": 0.89, "base_value": 0.2668, "risk_drivers": [{"parent_feature": "Tenure Months", "shap_impact": 0.1266}, {"parent_feature": "Contract", "shap_impact": 0.1224}], "protective_factors": [{"parent_feature": "Multiple Lines", "shap_impact": -0.0309}], "top_risk_driver": "Tenure Months", "top_protective_factor": "Multiple Lines", "attribution_method": "exact"}

    Note over Client,SHAP: 4. High-Throughput Batch Scoring
    Client->>API: POST /predict/batch [{"profile": {...}}, {"profile": {...}}]
    API->>ADP: vectorized batch encoding
    API->>BND: bundle.predict_risk(batch_df)
    API-->>Client: 200 OK {"predictions": [...], "count": N, "threshold_applied": 0.1, "model_algorithm": "RandomForestClassifier"}
```

---

### Figure 9: Single-Service Docker Deployment Topology

```mermaid
flowchart TB
    subgraph Clients["External Clients & Consumers"]
        REST_CLIENT["REST API Consumer\n(Postman / Webhooks / cURL)\nhttp://localhost:8000"]
        BROWSER_USER["Frontline Retention Agents & Executives\n(Web Browser)\nhttp://localhost:8501"]
    end

    subgraph DockerHost["Production Docker Host / Cloud VM Environment"]
        subgraph DockerCompose["docker-compose.yml Runtime Network (bridge)"]
            subgraph ChurnService["Container 1: churn-api (:8000)"]
                APPUSER_API["User: appuser (non-root UID/GID 10001)"]
                FASTAPI_APP["FastAPI Application\n(final_project.serving.api)"]
                UVICORN["Uvicorn ASGI Server (:8000)"]
                HEALTH["HEALTHCHECK Probe\n(curl -f http://localhost:8000/health)"]
                APPUSER_API --> UVICORN --> FASTAPI_APP
                HEALTH -.->|probes every 30s| UVICORN
            end
        end

        subgraph PersistentVolumes["Host Mounted Storage Volumes"]
            VOL_MODELS[("./models/\n(Read-Only Artifact Mount)\nmodel.joblib, metadata.json\nSHA-256 verified at startup")]
            VOL_DATA[("./data/ & ./reports/\n(Processed Data, Baseline, Live Batches, Plots)")]
        end
    end

    REST_CLIENT -->|HTTP :8000| UVICORN
    BROWSER_USER -->|HTTP :8501| STREAMLIT

    STREAMLIT -.->|internal REST triage requests| UVICORN
    VOL_MODELS ==>|ro mount| ChurnService

    style Clients fill:#0B1120,stroke:#3B82F6,color:#F9FAFB
    style DockerHost fill:#111827,stroke:#4B5563,color:#F9FAFB
    style DockerCompose fill:#1E1B4B,stroke:#8B5CF6,color:#F9FAFB
    style ChurnService fill:#064E3B,stroke:#10B981,color:#F9FAFB
    style PersistentVolumes fill:#1F2937,stroke:#F59E0B,color:#F9FAFB
```

---

## 🏆 Model Benchmark & Evaluation Diagnostics

All candidate model families were benchmarked across **5-Fold Stratified Cross-Validation** on 5,634 training samples:

| Rank | Model Architecture | Weighting Strategy | CV ROC-AUC (mean ± std) | CV PR-AUC (mean ± std) |
|:---:|---|---|:---:|:---:|
| 1 | Stacking Ensemble (Tree + Linear → LR) | Unweighted | 0.8629 ± 0.0117 | 0.6842 ± 0.0226 |
| 2 | Stacking Ensemble (Tree + Linear → LR) | Balanced | 0.8621 ± 0.0124 | 0.6834 ± 0.0239 |
| 3 | Soft Voting Ensemble (Tree + Linear) | Unweighted | 0.8615 ± 0.0108 | 0.6790 ± 0.0258 |
| 4 | Soft Voting Ensemble (Tree + Linear) | Balanced | 0.8611 ± 0.0121 | 0.6782 ± 0.0265 |
| 5 | Bagged Logistic Regression | Unweighted | 0.8591 ± 0.0125 | 0.6802 ± 0.0197 |
| 6 | Bagged Logistic Regression | Balanced | 0.8590 ± 0.0125 | 0.6794 ± 0.0202 |
| 7 | Logistic Regression (Scaled) | Unweighted | 0.8589 ± 0.0126 | 0.6796 ± 0.0200 |
| 8 | Logistic Regression (Scaled) | Balanced | 0.8588 ± 0.0125 | 0.6786 ± 0.0208 |
| 9 | LightGBM | Balanced (`scale_pos_weight`) | 0.8528 ± 0.0104 | 0.6668 ± 0.0283 |
| 10 | LightGBM | Native Unweighted | 0.8517 ± 0.0083 | 0.6680 ± 0.0280 |
| 11 | MLP Neural Network (Scaled) | Unweighted (`MLPClassifier` lacks `class_weight`) | 0.8496 ± 0.0144 | 0.6469 ± 0.0202 |
| 12 | MLP Neural Network (Scaled) | Native Unweighted | 0.8496 ± 0.0144 | 0.6469 ± 0.0202 |
| 13 | Random Forest | Balanced (`class_weight`) | 0.8482 ± 0.0114 | 0.6450 ± 0.0328 |
| 14 | Random Forest | Native Unweighted | 0.8474 ± 0.0107 | 0.6443 ± 0.0310 |
| 15 | XGBoost | Native Unweighted | 0.8382 ± 0.0120 | 0.6401 ± 0.0298 |
| 16 | XGBoost | Balanced (`scale_pos_weight`) | 0.8379 ± 0.0093 | 0.6431 ± 0.0249 |
| 17 | K-Nearest Neighbors (Scaled) | Native Unweighted | 0.8329 ± 0.0088 | 0.5878 ± 0.0230 |

*Note: `churn benchmark --all` emits 17 rows across all 9 candidate families; `MLPClassifier` lacks a `class_weight` parameter (see [GLOSSARY.md](GLOSSARY.md)), so Rank 11 and Rank 12 both execute unweighted. The production artifact is a `RandomForestClassifier` refit on train+validation (80%) with the cost-optimal cutoff `0.10` calibrated on the 10% validation split. In the Streamlit dashboard's **Model benchmark** tab, the interactive **Train & Evaluate Candidate** panel also supports live in-memory training and side-by-side holdout comparison (Holdout ROC-AUC, PR-AUC, Optimal Cutoff, Holdout Cost Savings, and Train Time) against the production champion without mutating disk artifacts.*

### Production Holdout Evaluation (1,409 Unseen Customers)

- **Algorithm**: `RandomForestClassifier` (unweighted)
- **Train / Validation / Holdout**: 4,929 / 705 / 1,409 (70/10/20 stratified)
- **Holdout ROC-AUC**: `0.8436` | **PR-AUC**: `0.6442` | **Brier Calibration**: `0.1373` (<0.15 strong calibration)
- **CV ROC-AUC**: `0.8404 ± 0.0061`
- **Artifact SHA-256**: `afe133c734fc4096900a8f69da3162bab38d47ff38d73fbb3b6f4f5fb5b4b38e`
- **Model Timestamp**: `2026-11-27T08:00:34.519657+00:00`

| Decision Strategy | Threshold | Precision | Recall | F1 Score | F2 Score | False Negatives | False Positives | Expected Loss ($) |
|---|---|---|---|---|---|---|---|---|
| **Default Threshold** | `0.50` | 0.641 | 0.548 | 0.591 | 0.564 | 169 | 115 | **$36,100** |
| **Max F1 Threshold** | `0.43` | 0.608 | 0.650 | 0.628 | 0.641 | 131 | 157 | **$29,340** |
| **Cost-Optimal (ChurnOps)** | **`0.10`** | 0.401 | **0.941** | 0.563 | **0.742** | **22** | 525 | **$14,900** |

Business Loss Formula: $\text{Loss} = 200 \times \text{FN} + 20 \times \text{FP}$. Shifting the cutoff from `0.50` to `0.10` captures 147 additional at-risk churners, reducing missed-churn loss from $33,800 to $4,400, for a net business savings of **$21,200.00 (58.7% reduction)**.

### 🔍 Interpretability & Frontline Explainability

ChurnOps decomposes 27 one-hot preprocessed features back into intuitive parent business domains using SHAP `TreeExplainer`:
- **Top Churn Risk Drivers (+)**: Month-to-month contracts, Fiber optic internet without security add-ons, Electronic check payment, Short tenure (<6 months).
- **Top Protective Factors (-)**: Long-term multi-year contracts, DSL / bundled Tech Support & Online Backup, Automatic credit card / bank transfer billing.

---

## 🔄 Streaming Retraining Pipeline (ADR 0001)

Simulates production streaming conditions over an 8-week horizon with realistic operational constraints and zero in-sample leakage:
- **Disjoint 30/15/55 Split & Week-0 Baseline Clone**: `SimulationRunner` loads `models/model.joblib` solely to inherit the production estimator class and hyperparameters, fits a clean Week-0 baseline clone on a strictly disjoint **30%** pre-simulation partition, isolates a **15%** static `Reference Data` holdout, and streams the remaining **55%** population across 8 weekly batches.
- **2-Week Label Lag**: Customer churn status is confirmed only after 14 days of inactivity.
- **Covariate & Concept Drift**: Injected at Week 5 (`Monthly Charges` ×1.25, `Tenure Months` ×0.70, 30% label flip on high-charge retained customers). Week 5 peak PSI is driven by `Tenure Months` (`psi_max` `2.7779`; `psi_mean` `0.1713`).
- **Dual Triggering Architecture & Prequential `Live AUC`**:
  1. *Unsupervised PSI Monitor*: Detects feature distribution shifts (`PSI >= 0.25` → Significant Shift).
  2. *Supervised Decay Trigger*: Scores newly released labels strictly **prequentially (test-then-train)** before any retraining fit, firing when `Live AUC` drops **strictly > 0.05** below the historical peak (`live_auc < best_auc - 0.05`), compared apples-to-apples against `never_retrain_auc_live`.
- **Trigger Timeline & Recovery**: Zero false pre-drift retrains occur; retraining triggers at **Week 7** (`recent AUC 0.7720 < best 0.8587 - 0.05`). At **Week 8**, the retrained model recovers to **`0.8358` `Live AUC`** vs **`0.8122`** for the frozen `never_retrain_auc_live` baseline (+0.0236 AUC), while `never_retrain_auc_reference` holds flat at **`0.8308` AUC** on static reference.
- **Exponential Sample Decay**: Applies recency weight $w = 0.85^{\text{weeks\_old}}$ during retraining, preventing stale data from diluting recent drift patterns.
- **Artifacts**: Retrained checkpoints and metadata are exported to `models/retrained/week_N/` (week 7).
- **Interactive In-Memory Tuning**: In the Streamlit dashboard's **Drift & retraining** tab, the **Simulation settings** popover lets operators adjust `drift_start_week`, `auc_drop_threshold`, and `sample_decay_rate` and execute `run_simulation(..., save_artifacts=False)` in memory with one-click reset to the committed run (strictly non-mutating on disk artifacts).

---

## ⚡ Quickstart Guide

### 1. Prerequisites & Installation

Ensure Python 3.14+ and `uv` are installed on your machine:

```bash
# Clone repository
git clone https://github.com/Manwelws/Final-Project.git
cd "Final Project"

# Install all dependencies with uv
uv sync
```

### 2. Launch Full Local Demo (FastAPI + Dashboard — Recommended)

Launch both the FastAPI inference service and the Streamlit Operations Dashboard in one command:

```bash
uv run churn demo
```

`churn demo` automatically loads `.env` (without overriding existing shell environment variables), starts Uvicorn on port `8000`, waits for `GET /ready` to report healthy, wires `CHURN_API_URL` into the Streamlit child process on port `8501`, and cleanly terminates both processes on `Ctrl+C` or exit. Open **`http://localhost:8501`** (Dashboard) and **`http://localhost:8000/docs`** (Swagger API).

### 3. Launch the Streamlit Operations Dashboard (Standalone or Connected)

The dashboard provides a unified light-mode 3-view top-navigation workspace (**Executive overview**, **Customer triage**, and **Model & drift ops**) with a top-header **`API Connected`** / **`Standalone`** status pill:
- When FastAPI is reachable at `CHURN_API_URL` (default `http://127.0.0.1:8000`), **Customer triage** routes live scoring (`POST /predict`) and SHAP explanations (`POST /explain`) and the **Operations & Retention Copilot** routes turns (`POST /chat`) through FastAPI.
- When FastAPI is offline, the dashboard displays **`Standalone`** and transparently falls back to in-process execution with zero error banners.

```bash
# Launch via CLI subcommand
uv run churn dashboard --port 8501

# Or run directly via streamlit
uv run streamlit run src/final_project/dashboard/app.py
```
Open **`http://localhost:8501`** in your browser.

### 4. Launch the FastAPI Prediction Service

```bash
# Start FastAPI REST API via CLI subcommand
uv run churn serve --port 8000

# Or run directly via Uvicorn with auto-reload
uv run uvicorn final_project.serving.api:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger API documentation is available at **`http://localhost:8000/docs`**.

### 5. Run via Docker Compose

```bash
# Build and run containerized service
docker-compose up --build
```
The REST API will be accessible on port `8000` with automated container healthcheck probes.

### 6. Run Retraining Simulation

```bash
# Run 8-week streaming retraining pipeline
uv run python notebooks/simulate_retraining.py
```

### 7. Run Automated Test Suite

```bash
# Run all 277 automated tests
uv run pytest -q
```

---

## 💻 CLI Command Reference

The `churn` console CLI provides end-to-end management of the pipeline:

```bash
# 1. Benchmark candidate models with 5-fold cross-validation
uv run churn benchmark --all

# 2. Train baseline model or run Bayesian optimization
uv run churn train --algorithm random_forest
uv run churn train --tune --n-trials 50 --cv-folds 5

# 3. Evaluate model on holdout set and optimize cost cutoff
uv run churn evaluate --cost-fn 200 --cost-fp 20 --report-dir reports

# 4. Generate SHAP explainability plots and importance rankings
uv run churn explain --max-samples 150 --output-dir reports/figures

# 5. Run weekly streaming retraining & drift simulation
uv run churn simulate --n-weeks 8

# 6. Launch high-performance FastAPI inference microservice
uv run churn serve --port 8000 --host 0.0.0.0

# 7. Launch interactive Streamlit Operations Dashboard
uv run churn dashboard --port 8501 --host 0.0.0.0

# 8. Launch FastAPI + Streamlit Dashboard together (.env loader, /ready gate, CHURN_API_URL wiring, clean teardown)
uv run churn demo --api-port 8000 --dashboard-port 8501
```

---

## 🌐 REST API Endpoints

| Method | Endpoint | Description | Sample Payload |
|---|---|---|---|
| `GET` | `/health` | Shallow liveness healthcheck; returns model metadata | None |
| `GET` | `/ready` | Deep readiness check: verifies loaded model bundle and SHA-256 artifact integrity | None |
| `POST` | `/predict` | Single customer prediction with risk tier | `{"CustomerID": "cust-001", "Gender": "Female", "Senior Citizen": "No", "Partner": "No", "Dependents": "No", "Tenure Months": 2.0, "Phone Service": "Yes", "Multiple Lines": "No", "Internet Service": "Fiber optic", "Online Security": "No", "Online Backup": "No", "Device Protection": "No", "Tech Support": "No", "Streaming TV": "Yes", "Streaming Movies": "Yes", "Contract": "Month-to-month", "Paperless Billing": "Yes", "Payment Method": "Electronic check", "Monthly Charges": 89.5, "Total Charges": 179.0, "CLTV": 3200.0}` |
| `POST` | `/predict/batch` | High-throughput batch scoring (list `[...]` or `{"items": [...]}`) | `[{"Gender": "Female", "Senior Citizen": "No", "Partner": "No", "Dependents": "No", "Tenure Months": 2.0, "Phone Service": "Yes", "Multiple Lines": "No", "Internet Service": "Fiber optic", "Online Security": "No", "Online Backup": "No", "Device Protection": "No", "Tech Support": "No", "Streaming TV": "Yes", "Streaming Movies": "Yes", "Contract": "Month-to-month", "Paperless Billing": "Yes", "Payment Method": "Electronic check", "Monthly Charges": 89.5, "Total Charges": 179.0, "CLTV": 3200.0}]` |
| `POST` | `/explain` | Signed parent SHAP attribution decomposition | `{"profile": {"Gender": "Female", "Senior Citizen": "No", "Partner": "No", "Dependents": "No", "Tenure Months": 2.0, "Phone Service": "Yes", "Multiple Lines": "No", "Internet Service": "Fiber optic", "Online Security": "No", "Online Backup": "No", "Device Protection": "No", "Tech Support": "No", "Streaming TV": "Yes", "Streaming Movies": "Yes", "Contract": "Month-to-month", "Paperless Billing": "Yes", "Payment Method": "Electronic check", "Monthly Charges": 89.5, "Total Charges": 179.0, "CLTV": 3200.0}}` |
| `POST` | `/chat` | Stateless Operations & Retention Copilot turn with 6 read-only grounded tools | `{"message": "Explain why customer 4873-ILOLJ is at risk", "history": [], "context": {"active_page": "Customer triage", "selected_customer_id": "4873-ILOLJ"}, "provider_override": "auto"}` |

---

## 🤖 Operations & Retention Copilot

ChurnOps includes a grounded, read-only **Operations & Retention Copilot** exposed both via `POST /chat` and a native right-side drawer in the Streamlit Operations Dashboard (`src/final_project/dashboard/copilot_drawer.py`):

- **6 Read-Only Grounded Tools** (`src/final_project/copilot/tools.py`, backed by `src/final_project/analytics.py`):
  1. `get_portfolio_summary` — holdout risk tier distribution, Cost-Optimal Cutoff savings, and retention ROI.
  2. `list_high_risk_customers` — top at-risk holdout accounts filtered by risk tier, contract, and monthly charges.
  3. `lookup_customer` — full CRM profile, predicted probability, operational risk tier, and retention playbook.
  4. `explain_customer` — signed parent-feature SHAP risk drivers and protective factors.
  5. `simulate_what_if` — 5-lever Counterfactual What-If simulation (`Contract`, `Monthly Charges`, `Tech Support`, `Online Security`, `Payment Method`).
  6. `get_drift_and_model_status` — weekly PSI drift metrics, prequential `Live AUC` timeline, and Week 7 retraining recovery.
- **Fail-Fast Provider Chain**: Automatically routes `Gemini → OpenRouter → Groq` (`src/final_project/copilot/providers.py`). If no API keys are configured or cloud providers are unreachable, `POST /chat` still returns HTTP `200` with `provider_used="unavailable"` and an actionable fallback notice.
- **Configuration (`.env`)**: Set any subset of `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, and `GROQ_API_KEY` in `.env` (or environment variables).
- **Right-Side Streamlit Drawer**: Toggleable from the top header with a provider override selector (`Auto`, `Gemini 2.5 Flash`, `OpenRouter`, `Groq`) and **3×4 page-aware starter pills** (4 tailored quick prompts per view across `Executive overview`, `Customer triage`, and `Model & drift ops`).

---

## 📁 Repository Structure

```
├── data/
│   ├── processed/                # Authoritative source of truth
│   │   ├── X_features.csv        # 7,043 × 27 preprocessed numeric features
│   │   ├── y_target.csv          # Churn Value binary labels (0/1)
│   │   └── Telco_customer_churn_cleaned.csv
│   ├── raw/                      # Original source Excel file (.xlsx)
│   ├── reference/                # Static pre-drift reference holdout (15% of population)
│   ├── live/                     # Streaming weekly batches (weeks 1–8)
│   └── drift/                    # Output drift metrics CSV
├── models/
│   ├── model.joblib              # Serialized production model artifact
│   ├── metadata.json             # Typed training & evaluation metadata
│   └── retrained/                # Retrained checkpoints per week (week_7)
│       └── week_N/
│           └── metrics.json
├── notebooks/
│   ├── cleaning_for_retraining.ipynb
│   └── simulate_retraining.py    # Retraining simulation runner
├── reports/                      # Holdout evaluation markdown & SHAP plots
│   ├── evaluation_report.md
│   └── figures/
├── src/final_project/
│   ├── __init__.py               # Package marker
│   ├── analytics.py              # Streamlit-free cohort scoring, ROI & What-If engine
│   ├── cli.py                    # Unified console CLI (`churn`)
│   ├── copilot/                  # Operations & Retention Copilot (6 tools + LLM chain)
│   │   ├── __init__.py
│   │   ├── providers.py          # Fail-fast Gemini → OpenRouter → Groq adapters
│   │   ├── schemas.py            # /chat Pydantic v2 request/response contracts
│   │   ├── service.py            # Stateless tool-calling Copilot orchestrator
│   │   └── tools.py              # 6 read-only grounded tools & schema adapters
│   ├── data.py                   # Data loaders & stratified splitting
│   ├── domain/                   # CostMatrix & business domain models (risk, policies)
│   ├── reporting.py              # Evaluation report & figure generation
│   ├── drift.py                  # PSI & streaming drift algorithms
│   ├── evaluation.py             # Evaluation & threshold optimization
│   ├── explainability.py         # SHAP TreeExplainer & parent grouping
│   ├── models.py                 # Model factories & benchmark
│   ├── pipeline.py               # Training pipeline orchestration
│   ├── registry.py               # ModelBundle & metadata schemas
│   ├── simulation.py             # Streaming engine implementation
│   ├── tuning.py                 # Optuna & MLflow Bayesian tuning
│   ├── serving/                  # FastAPI REST service & adapters
│   │   ├── __init__.py
│   │   ├── api.py                # FastAPI app & 6 routes (incl. POST /chat)
│   │   ├── schemas.py            # Pydantic v2 request/response schemas
│   │   └── adapter.py            # Profile ↔ feature-vector resolution
│   └── dashboard/                # Streamlit Operations Dashboard (3-view top-nav)
│       ├── __init__.py
│       ├── app.py                # 3-view top-navigation router
│       ├── copilot_drawer.py     # Right-side Copilot drawer & 3×4 starter pills
│       ├── styles.py             # Light-mode design tokens & formatters
│       ├── state.py              # Cached loaders, ROI & What-If engine
│       └── pages/                # Executive overview, Customer triage, Model & drift ops
├── tests/                        # 277 automated pytest test cases across 27 modules (incl. test_demo_readiness.py)
├── docs/
│   ├── architecture.md           # Canonical system architecture
│   ├── presentation.md           # Slide deck & defense runbook
│   ├── adr/                      # Architecture Decision Records (0001, 0002)
│   └── deployment/
│       └── azure.md              # Azure Container Apps deployment guide
├── .github/
│   └── workflows/
│       └── ci.yml                # CI: ruff, pytest, docker build
├── mlflow.db                     # MLflow SQLite tracking store
├── pyproject.toml
├── uv.lock
├── Dockerfile
├── docker-compose.yml
├── AGENTS.md
├── GLOSSARY.md
└── README.md
```

---

## 📄 License & Academic Integrity

Developed for educational and technical portfolio assessment within the **DEPI Machine Learning Engineering Track**. All rights reserved.
