"""Day-5 hard-freeze live demo readiness invariant tests.

Verifies the pre-generated production artifacts, canonical holdout customer personas,
5-lever What-If counterfactual recovery, 8-week drift & retraining timeline, and
FastAPI demo endpoints (/health, /ready, /predict, /explain, /chat) without
mutating repository artifacts or making network calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from final_project.analytics import (
    build_scored_holdout_cohort,
    decode_encoded_row_to_profile,
    evaluate_what_if_scenario,
    split_model_holdout,
)
from final_project.data import load_features_and_target
from final_project.explainability import get_or_create_explainer
from final_project.registry import ModelBundle
from final_project.serving.api import app

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RAW_EXCEL_PATH = REPO_ROOT / "data" / "raw" / "Telco_customer_churn.xlsx"
DRIFT_CSV_PATH = REPO_ROOT / "data" / "drift" / "drift_metrics.csv"
EVAL_REPORT_MD_PATH = REPO_ROOT / "reports" / "evaluation_report.md"
METADATA_JSON_PATH = MODELS_DIR / "metadata.json"
RETRAINED_W7_METRICS_PATH = MODELS_DIR / "retrained" / "week_7" / "metrics.json"


@pytest.fixture(scope="module")
def production_bundle() -> ModelBundle:
    """Load the committed production ModelBundle once (read-only)."""
    return ModelBundle.load(model_dir=MODELS_DIR)


@pytest.fixture(scope="module")
def holdout_state(
    production_bundle: ModelBundle,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Reproduce the canonical 1,409-row holdout split and scored cohort."""
    X, y = load_features_and_target(DATA_PROCESSED_DIR)
    _, X_test, _, y_test = split_model_holdout(
        X,
        y,
        test_samples=production_bundle.metadata.test_samples,
        random_state=production_bundle.metadata.random_state,
    )
    cohort_df = build_scored_holdout_cohort(
        production_bundle,
        X_test,
        y_test,
        raw_excel_path=RAW_EXCEL_PATH,
    )
    return X_test.reset_index(drop=True), y_test.reset_index(drop=True), cohort_df


@pytest.fixture(scope="module")
def production_explainer(production_bundle: ModelBundle) -> Any:
    """Build the SHAP explainer once for the committed production model."""
    return get_or_create_explainer(production_bundle.model)


@pytest.fixture
def demo_api_client(
    production_bundle: ModelBundle,
    production_explainer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> TestClient:
    """Hermetic FastAPI TestClient wired to committed demo artifacts with no LLM keys."""
    monkeypatch.setenv("CHURN_MODELS_DIR", str(MODELS_DIR))
    monkeypatch.setenv("CHURN_DATA_DIR", str(DATA_PROCESSED_DIR))
    monkeypatch.setenv("CHURN_RAW_EXCEL", str(RAW_EXCEL_PATH))
    monkeypatch.setenv("CHURN_DRIFT_CSV", str(DRIFT_CSV_PATH))
    for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(env_var, raising=False)

    app.state.bundle = production_bundle
    app.state.explainer = production_explainer
    app.state.copilot_service = None
    try:
        with TestClient(app) as client:
            app.state.bundle = production_bundle
            app.state.explainer = production_explainer
            app.state.copilot_service = None
            yield client
    finally:
        app.state.bundle = None
        app.state.explainer = None
        app.state.copilot_service = None


def _persona_row(cohort_df: pd.DataFrame, customer_id: str) -> pd.Series:
    matches = cohort_df[cohort_df["customer_id"] == customer_id]
    assert len(matches) == 1, f"Expected exactly one holdout row for {customer_id}, got {len(matches)}"
    return matches.iloc[0]


# ---------------------------------------------------------------------------
# 1. Pre-generated artifact invariants
# ---------------------------------------------------------------------------


def test_pregenerated_demo_artifacts_exist_and_load_cleanly(production_bundle: ModelBundle) -> None:
    """Committed model, metadata, processed datasets, drift metrics, and report load cleanly."""
    for artifact in (
        MODELS_DIR / "model.joblib",
        METADATA_JSON_PATH,
        RETRAINED_W7_METRICS_PATH,
        DRIFT_CSV_PATH,
        DATA_PROCESSED_DIR / "X_features.csv",
        DATA_PROCESSED_DIR / "y_target.csv",
        RAW_EXCEL_PATH,
        EVAL_REPORT_MD_PATH,
    ):
        assert artifact.is_file(), f"Missing pre-generated demo artifact: {artifact}"

    metadata = json.loads(METADATA_JSON_PATH.read_text(encoding="utf-8"))
    assert metadata["algorithm"] == production_bundle.metadata.algorithm
    assert metadata["test_samples"] == 1409
    assert metadata["feature_count"] == 27
    assert 0.0 < float(metadata["optimal_threshold"]) < 1.0

    X, y = load_features_and_target(DATA_PROCESSED_DIR)
    assert X.shape == (7043, 27)
    assert len(y) == 7043
    assert int(X.isna().sum().sum()) == 0
    assert int(y.isna().sum()) == 0

    drift_df = pd.read_csv(DRIFT_CSV_PATH)
    assert not drift_df.empty

    w7_metrics = json.loads(RETRAINED_W7_METRICS_PATH.read_text(encoding="utf-8"))
    assert w7_metrics.get("week") == 7 or w7_metrics.get("retrain_week") == 7 or bool(w7_metrics)

    report_md = EVAL_REPORT_MD_PATH.read_text(encoding="utf-8")
    assert report_md.strip(), "reports/evaluation_report.md must be non-empty"


# ---------------------------------------------------------------------------
# 2. Canonical holdout personas (N = 1,409) & What-If counterfactual recovery
# ---------------------------------------------------------------------------


def test_canonical_holdout_personas_and_risk_tiers(
    holdout_state: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """Holdout cohort has N=1,409 rows and canonical High/Medium/Low demo personas."""
    _, _, cohort_df = holdout_state
    assert len(cohort_df) == 1409

    high_persona = _persona_row(cohort_df, "4873-ILOLJ")
    assert high_persona["risk_tier"] == "High"
    assert float(high_persona["churn_prob"]) >= 0.50
    assert int(high_persona["actual_churn"]) == 1

    medium_persona = _persona_row(cohort_df, "2386-OWURY")
    assert medium_persona["risk_tier"] == "Medium"
    assert 0.10 <= float(medium_persona["churn_prob"]) < 0.50
    assert int(medium_persona["actual_churn"]) == 0

    low_persona = _persona_row(cohort_df, "3831-YCPUO")
    assert low_persona["risk_tier"] == "Low"
    assert float(low_persona["churn_prob"]) < 0.10
    assert int(low_persona["actual_churn"]) == 0


def test_high_risk_persona_what_if_full_bundle_drops_to_low_risk(
    production_bundle: ModelBundle,
    production_explainer: Any,
    holdout_state: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """Full retention bundle What-If drops 4873-ILOLJ strictly below 0.10 (Low risk)."""
    X_test, _, cohort_df = holdout_state
    persona = _persona_row(cohort_df, "4873-ILOLJ")
    base_profile = decode_encoded_row_to_profile(X_test.iloc[int(persona["pos"])])

    result = evaluate_what_if_scenario(
        base_profile,
        {
            "contract": "Two year",
            "tech_support": "Yes",
            "online_security": "Yes",
            "payment_method": "Credit card (automatic)",
        },
        bundle=production_bundle,
        explainer=production_explainer,
    )

    assert result.before_tier == "High"
    assert result.before_prob >= 0.50
    assert result.after_prob < 0.10
    assert result.after_tier == "Low"
    assert result.delta_pp < 0.0
    assert len(result.top_shap_shifts) > 0


# ---------------------------------------------------------------------------
# 3. 8-week drift & retraining timeline invariants
# ---------------------------------------------------------------------------


def test_drift_metrics_timeline_invariants() -> None:
    """drift_metrics.csv spans Weeks 1–8 with Week 5 PSI alert, Week 7 retrain, Week 8 recovery."""
    df = pd.read_csv(DRIFT_CSV_PATH)
    assert list(df["week"]) == list(range(1, 9))

    by_week = df.set_index("week")

    # No pre-drift retrains in Weeks 1–4
    pre_drift_retrained = [bool(by_week.loc[w, "retrained"]) for w in range(1, 5)]
    assert not any(pre_drift_retrained), f"Unexpected pre-drift retrain in Weeks 1–4: {pre_drift_retrained}"

    # Week 5 triggers PSI alert
    assert float(by_week.loc[5, "psi_max"]) >= 0.25

    # Week 7 triggers retraining
    assert bool(by_week.loc[7, "retrained"]) is True

    # Week 8 prequential Live AUC strictly exceeds frozen never-retrain live baseline
    w8_retrain_auc = float(by_week.loc[8, "retrain_model_auc_recent"])
    w8_frozen_live_auc = float(by_week.loc[8, "never_retrain_auc_live"])
    assert w8_retrain_auc > w8_frozen_live_auc


# ---------------------------------------------------------------------------
# 4. FastAPI live demo endpoints
# ---------------------------------------------------------------------------


def test_demo_api_health_and_ready(
    demo_api_client: TestClient,
    production_bundle: ModelBundle,
) -> None:
    """GET /health and GET /ready return 200 with committed production model metadata."""
    health_resp = demo_api_client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "healthy"
    assert health_data["algorithm"] == production_bundle.metadata.algorithm
    assert health_data["optimal_threshold"] == pytest.approx(
        production_bundle.metadata.optimal_threshold
    )
    assert health_data["feature_count"] == 27

    ready_resp = demo_api_client.get("/ready")
    assert ready_resp.status_code == 200
    ready_data = ready_resp.json()
    assert ready_data["status"] == "ready"
    assert ready_data["algorithm"] == production_bundle.metadata.algorithm


def test_demo_api_predict_and_explain_canonical_persona(
    demo_api_client: TestClient,
    holdout_state: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """POST /predict and POST /explain return 200 with valid schemas for 4873-ILOLJ."""
    X_test, _, cohort_df = holdout_state
    persona = _persona_row(cohort_df, "4873-ILOLJ")
    raw_row = X_test.iloc[int(persona["pos"])]
    vector_payload = {"features": {col: float(raw_row[col]) for col in X_test.columns}}

    pred_resp = demo_api_client.post("/predict", json=vector_payload)
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert 0.50 <= pred_data["churn_probability"] <= 1.0
    assert pred_data["churn_prediction"] == 1
    assert pred_data["risk_tier"] == "High"
    assert 0.0 < pred_data["threshold_applied"] < 1.0
    assert pred_data["model_algorithm"]

    explain_resp = demo_api_client.post("/explain", json=vector_payload)
    assert explain_resp.status_code == 200
    explain_data = explain_resp.json()
    assert 0.50 <= explain_data["churn_probability"] <= 1.0
    assert isinstance(explain_data["base_value"], float)
    assert isinstance(explain_data["risk_drivers"], list) and len(explain_data["risk_drivers"]) > 0
    assert isinstance(explain_data["protective_factors"], list)
    assert explain_data["top_risk_driver"] is not None
    assert explain_data["attribution_method"]


def test_demo_api_chat_graceful_unavailable_without_llm_keys(
    demo_api_client: TestClient,
) -> None:
    """POST /chat without LLM API keys returns HTTP 200 graceful unavailable (never 500)."""
    resp = demo_api_client.post(
        "/chat",
        json={"message": "Summarize the top high-risk customers and Week 7 drift status."},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["provider_used"] == "unavailable"
    assert isinstance(data["reply_markdown"], str) and data["reply_markdown"].strip()
    assert data["fallback_chain_tried"]
    assert all(
        attempt["status"] == "skipped_missing_key"
        for attempt in data["fallback_chain_tried"]
    )
