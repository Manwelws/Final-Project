import logging
import zlib
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from final_project.serving.api import app, predict_churn
from final_project.serving.adapter import MODEL_FEATURE_NAMES, encode_raw_profile
from final_project.serving.schemas import CustomerProfileRaw
from final_project.registry import ModelBundle


def make_full_raw_profile(**overrides) -> dict:
    base = {
        "Gender": "Female",
        "Senior Citizen": "No",
        "Partner": "Yes",
        "Dependents": "No",
        "Tenure Months": 12.0,
        "Phone Service": "Yes",
        "Multiple Lines": "No",
        "Internet Service": "Fiber optic",
        "Online Security": "No",
        "Online Backup": "No",
        "Device Protection": "No",
        "Tech Support": "No",
        "Streaming TV": "Yes",
        "Streaming Movies": "Yes",
        "Contract": "Month-to-month",
        "Paperless Billing": "Yes",
        "Payment Method": "Electronic check",
        "Monthly Charges": 85.5,
        "Total Charges": 1026.0,
        "CLTV": 3200.0,
    }
    base.update(overrides)
    return base


@pytest.fixture
def client(synthetic_model_bundle_dir, monkeypatch):
    monkeypatch.setenv("CHURN_MODELS_DIR", str(synthetic_model_bundle_dir))
    bundle = ModelBundle.load(model_dir=synthetic_model_bundle_dir)
    app.state.bundle = bundle
    app.state.explainer = None
    app.state.copilot_service = None
    with TestClient(app) as test_client:
        app.state.bundle = bundle
        app.state.explainer = None
        app.state.copilot_service = None
        yield test_client
    app.state.bundle = None
    app.state.explainer = None
    app.state.copilot_service = None


def test_health_endpoint_contract(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "algorithm" in data
    assert "model_algorithm" in data
    assert data["algorithm"] == data["model_algorithm"]
    assert 0.0 < data["optimal_threshold"] < 1.0
    assert data["feature_count"] > 0
    assert "model_timestamp" in data


def test_health_liveness_when_bundle_unloaded(client):
    app.state.bundle = None
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["algorithm"] == "unloaded"


def test_ready_endpoint_contract(client):
    # Ready when bundle loaded
    response = client.get("/ready")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"
    assert "algorithm" in data

    # 503 when bundle is unloaded
    app.state.bundle = None
    resp_unready = client.get("/ready")
    assert resp_unready.status_code == 503


def test_predict_raw_profile_matches_preprocessed_vector(client):
    raw_payload = make_full_raw_profile()

    # Predict via raw business profile
    resp_raw = client.post("/predict", json=raw_payload)
    assert resp_raw.status_code == 200
    data_raw = resp_raw.json()

    # Pre-encode into exact 27-feature vector and predict
    profile = CustomerProfileRaw.model_validate(raw_payload)
    encoded_df = encode_raw_profile(profile)
    vector_features = {col: float(encoded_df[col].iloc[0]) for col in MODEL_FEATURE_NAMES}
    resp_vec = client.post("/predict", json={"features": vector_features})
    assert resp_vec.status_code == 200
    data_vec = resp_vec.json()

    # Scores and decisions must match exactly
    assert data_raw["churn_probability"] == data_vec["churn_probability"]
    assert data_raw["churn_prediction"] == data_vec["churn_prediction"]
    assert data_raw["risk_tier"] == data_vec["risk_tier"]
    assert data_raw["threshold_applied"] == data_vec["threshold_applied"]
    assert 0.0 < data_raw["threshold_applied"] < 1.0


def test_predict_threshold_calibration_and_risk_tiers(client):
    # High risk profile: month-to-month, high charges, low tenure, fiber optic, no security
    high_risk = make_full_raw_profile(
        Contract="Month-to-month",
        **{
            "Internet Service": "Fiber optic",
            "Tenure Months": 1.0,
            "Monthly Charges": 105.0,
            "Total Charges": 105.0,
            "Payment Method": "Electronic check",
            "Online Security": "No",
            "Tech Support": "No",
        }
    )
    resp = client.post("/predict", json=high_risk)
    assert resp.status_code == 200
    data = resp.json()
    assert data["threshold_applied"] == 0.12
    assert data["risk_tier"] in ("Medium", "High")
    assert data["churn_prediction"] == 1

    # Low risk profile: two year contract, high tenure, low charges
    low_risk = make_full_raw_profile(
        Contract="Two year",
        **{
            "Internet Service": "No",
            "Tenure Months": 70.0,
            "Monthly Charges": 20.0,
            "Total Charges": 1400.0,
            "Payment Method": "Credit card (automatic)",
            "Online Security": "No",
            "Tech Support": "No",
        }
    )
    resp_low = client.post("/predict", json=low_risk)
    assert resp_low.status_code == 200
    data_low = resp_low.json()
    assert data_low["churn_probability"] < 0.12
    assert data_low["churn_prediction"] == 0
    assert data_low["risk_tier"] == "Low"


def test_predict_batch_vectorized_scoring_dict_and_bare_list(client):
    item1 = make_full_raw_profile(
        CustomerID="cust-101",
        Contract="Month-to-month",
        **{"Monthly Charges": 95.0, "Total Charges": 950.0}
    )
    item2 = make_full_raw_profile(
        CustomerID="cust-102",
        Contract="Two year",
        **{"Tenure Months": 65.0, "Monthly Charges": 22.0, "Total Charges": 1430.0}
    )
    item3 = {
        "customer_id": "cust-103",
        "features": {col: 0.1 for col in MODEL_FEATURE_NAMES},
    }

    # 1. Alias shape {"items": [...]}
    batch_payload = {"items": [item1, item2, item3]}
    response = client.post("/predict/batch", json=batch_payload)
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 3
    assert len(data["predictions"]) == 3
    assert data["predictions"][0]["customer_id"] == "cust-101"
    assert data["predictions"][1]["customer_id"] == "cust-102"
    assert data["predictions"][2]["customer_id"] == "cust-103"
    assert data["threshold_applied"] == 0.12

    # 2. Bare array shape [...]
    resp_bare = client.post("/predict/batch", json=[item1, item2, item3])
    assert resp_bare.status_code == 200
    data_bare = resp_bare.json()
    assert data_bare["count"] == 3
    assert data_bare["predictions"][0]["churn_probability"] == data["predictions"][0]["churn_probability"]


def test_explain_signed_attributions_and_cached_explainer(client):
    payload = make_full_raw_profile(
        Contract="Month-to-month",
        **{
            "Internet Service": "Fiber optic",
            "Tenure Months": 2.0,
            "Monthly Charges": 98.0,
            "Total Charges": 196.0,
            "Payment Method": "Electronic check",
        }
    )
    # First call initializes cached explainer
    assert getattr(app.state, "explainer", None) is None
    response = client.post("/explain", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert 0.0 <= data["churn_probability"] <= 1.0
    assert isinstance(data["base_value"], float)
    assert len(data["risk_drivers"]) > 0
    assert len(data["protective_factors"]) > 0
    assert data.get("attribution_method") in ("exact", "approximate")

    # Explainer should now be cached on app state
    cached_explainer = getattr(app.state, "explainer", None)
    assert cached_explainer is not None

    # Risk drivers push probability up (positive)
    for driver in data["risk_drivers"]:
        assert driver["shap_impact"] > 0
        assert driver["impact"] > 0
        assert isinstance(driver["parent_feature"], str)
        assert isinstance(driver["feature"], str)

    # Protective factors push probability down (negative)
    for factor in data["protective_factors"]:
        assert factor["shap_impact"] < 0
        assert factor["impact"] < 0
        assert isinstance(factor["parent_feature"], str)
        assert isinstance(factor["feature"], str)

    assert data["top_risk_driver"] is not None
    assert data["top_protective_factor"] is not None

    # Second call should reuse the same cached explainer instance
    resp2 = client.post("/explain", json=payload)
    assert resp2.status_code == 200
    assert getattr(app.state, "explainer", None) is cached_explainer


def test_validation_errors_and_boundary_handling(client):
    # 1. Empty dict returns 422
    resp_empty = client.post("/predict", json={})
    assert resp_empty.status_code == 422

    # 2. Unknown keys return 422 (extra="forbid")
    resp_extra = client.post("/predict", json=make_full_raw_profile(ExtraAttribute=999))
    assert resp_extra.status_code == 422

    # 3. Negative tenure violates ge=0.0
    resp_neg = client.post("/predict", json=make_full_raw_profile(**{"Tenure Months": -5.0}))
    assert resp_neg.status_code == 422

    # 4. Negative monthly charges violates ge=0.0
    resp_charges = client.post("/predict", json=make_full_raw_profile(**{"Monthly Charges": -100.0}))
    assert resp_charges.status_code == 422

    # 5. Empty batch items list violates min_length=1
    resp_empty_batch = client.post("/predict/batch", json={"items": []})
    assert resp_empty_batch.status_code == 422

    resp_empty_list = client.post("/predict/batch", json=[])
    assert resp_empty_list.status_code == 422

    # 6. Missing feature in feature vector returns 422
    incomplete_features = {col: 0.1 for col in MODEL_FEATURE_NAMES[:15]}
    resp_missing = client.post("/predict", json={"features": incomplete_features})
    assert resp_missing.status_code == 422


def _make_validation_error() -> ValidationError:
    try:
        CustomerProfileRaw.model_validate({})
    except ValidationError as exc:
        return exc
    raise AssertionError("Expected ValidationError")


@pytest.mark.parametrize(
    "exc",
    [
        FileNotFoundError("Model artifact not found"),
        ValueError("SHA-256 mismatch for model artifact"),
        OSError("Permission denied reading model"),
        zlib.error("Corrupted compressed model artifact"),
        IndexError("Malformed legacy model artifact"),
    ],
)
def test_startup_and_lazy_model_load_domain_failures(monkeypatch, caplog, exc):
    def _raise_load(*args, **kwargs):
        raise exc

    monkeypatch.setattr(ModelBundle, "load", _raise_load)
    app.state.bundle = None
    app.state.explainer = None
    app.state.load_error = None

    try:
        with caplog.at_level(logging.ERROR, logger="final_project.serving.api"):
            with TestClient(app) as tc:
                assert any(
                    r.levelno == logging.ERROR and "Failed to load ModelBundle on startup" in r.message
                    for r in caplog.records
                )

                health_resp = tc.get("/health")
                assert health_resp.status_code == 200
                assert health_resp.json()["algorithm"] == "unloaded"

                ready_resp = tc.get("/ready")
                assert ready_resp.status_code == 503

                caplog.clear()
                pred_resp = tc.post("/predict", json=make_full_raw_profile())
                assert pred_resp.status_code == 503
                assert any(
                    r.levelno == logging.ERROR and "Failed to load ModelBundle" in r.message
                    for r in caplog.records
                )
    finally:
        app.state.bundle = None
        app.state.explainer = None
        app.state.load_error = None


@pytest.mark.parametrize(
    "endpoint,target_name,payload_factory",
    [
        ("/predict", "resolve_to_dataframe", lambda: make_full_raw_profile()),
        ("/predict/batch", "encode_batch_profiles", lambda: {"items": [make_full_raw_profile()]}),
        ("/explain", "resolve_to_dataframe", lambda: make_full_raw_profile()),
    ],
)
@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: ValueError("invalid feature value"),
        lambda: TypeError("unexpected feature type"),
        lambda: OverflowError("feature value outside float range"),
        _make_validation_error,
    ],
)
def test_input_resolution_domain_errors_return_422(
    client, monkeypatch, endpoint, target_name, payload_factory, exc_factory
):
    def _raise_input(*args, **kwargs):
        raise exc_factory()

    monkeypatch.setattr(f"final_project.serving.api.{target_name}", _raise_input)
    resp = client.post(endpoint, json=payload_factory())
    assert resp.status_code == 422


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("SHAP TreeExplainer failure"),
        ValueError("SHAP shape mismatch"),
    ],
)
def test_explain_computation_domain_errors_return_500_and_log_error(
    client, monkeypatch, caplog, exc
):
    def _raise_explain(*args, **kwargs):
        raise exc

    monkeypatch.setattr("final_project.serving.api.explain_customer_instance", _raise_explain)
    with caplog.at_level(logging.ERROR, logger="final_project.serving.api"):
        resp = client.post("/explain", json=make_full_raw_profile())
    assert resp.status_code == 500
    assert any(
        r.levelno == logging.ERROR and "Error computing SHAP explanation" in r.message
        for r in caplog.records
    )


class _UnexpectedNonDomainError(Exception):
    """Sentinel non-domain exception that must not be swallowed by narrow handlers."""


def test_unexpected_non_domain_exception_propagates_on_startup(monkeypatch):
    def _raise_unexpected(*args, **kwargs):
        raise _UnexpectedNonDomainError("bug outside domain exceptions")

    monkeypatch.setattr(ModelBundle, "load", _raise_unexpected)
    app.state.bundle = None
    try:
        with pytest.raises(_UnexpectedNonDomainError):
            with TestClient(app):
                pass
    finally:
        app.state.bundle = None


@pytest.mark.parametrize(
    "target_attr,clear_bundle,endpoint,payload_factory",
    [
        ("final_project.registry.ModelBundle.load", True, "/predict", lambda: make_full_raw_profile()),
        ("final_project.serving.api.resolve_to_dataframe", False, "/predict", lambda: make_full_raw_profile()),
        ("final_project.serving.api.resolve_to_dataframe", False, "/explain", lambda: make_full_raw_profile()),
        (
            "final_project.serving.api.encode_batch_profiles",
            False,
            "/predict/batch",
            lambda: {"items": [make_full_raw_profile()]},
        ),
        ("final_project.serving.api.explain_customer_instance", False, "/explain", lambda: make_full_raw_profile()),
    ],
)
def test_unexpected_non_domain_exceptions_propagate(
    client, monkeypatch, target_attr, clear_bundle, endpoint, payload_factory
):
    def _raise_unexpected(*args, **kwargs):
        raise _UnexpectedNonDomainError("bug outside domain exceptions")

    saved_bundle = app.state.bundle
    try:
        if clear_bundle:
            app.state.bundle = None
        monkeypatch.setattr(target_attr, _raise_unexpected)
        with pytest.raises(_UnexpectedNonDomainError):
            client.post(endpoint, json=payload_factory())
    finally:
        app.state.bundle = saved_bundle


def test_predict_docstring_and_openapi_reference_dynamic_threshold(client):
    doc = predict_churn.__doc__ or ""
    assert "0.12" not in doc
    assert "metadata.optimal_threshold" in doc

    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    predict_desc = openapi_resp.json()["paths"]["/predict"]["post"]["description"]
    assert "0.12" not in predict_desc
    assert "metadata.optimal_threshold" in predict_desc


class _FakeChatProvider:
    """Hermetic in-memory LLMProvider stub for POST /chat API tests."""

    def __init__(
        self,
        name: str,
        *,
        configured: bool = True,
        responses: list[object] | None = None,
    ) -> None:
        self.name = name
        self._configured = configured
        self._responses = list(responses or [])
        self.calls: list[dict[str, object]] = []

    def is_configured(self) -> bool:
        return self._configured

    def complete_turn(self, system_prompt, messages, timeout_seconds):
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "messages": list(messages),
                "timeout_seconds": timeout_seconds,
            }
        )
        if not self._responses:
            from final_project.copilot.providers import ProviderTurnResult

            return ProviderTurnResult(text="Done.", tool_calls=[])
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _build_api_copilot_service(bundle: ModelBundle, providers: list[object]):
    """Build a hermetic CopilotService backed by the synthetic bundle and a small holdout cohort."""
    import pandas as pd

    from final_project.analytics import build_scored_holdout_cohort
    from final_project.copilot.service import CopilotService
    from final_project.copilot.tools import CopilotToolbox

    profiles = [
        make_full_raw_profile(
            Contract="Month-to-month",
            **{"Tenure Months": 2.0, "Monthly Charges": 98.0, "Total Charges": 196.0},
        ),
        make_full_raw_profile(
            Contract="Two year",
            **{"Tenure Months": 64.0, "Monthly Charges": 24.0, "Total Charges": 1536.0},
        ),
    ]
    X_holdout = pd.concat(
        [encode_raw_profile(CustomerProfileRaw.model_validate(p)) for p in profiles],
        ignore_index=True,
    )
    y_holdout = pd.Series([1, 0], name="Churn Value")
    cohort_df = build_scored_holdout_cohort(
        bundle, X_holdout, y_holdout, raw_excel_path="nonexistent_raw.xlsx"
    )
    toolbox = CopilotToolbox(
        bundle=bundle,
        cohort_df=cohort_df,
        X_test=X_holdout,
        y_test=y_holdout,
    )
    return CopilotService(toolbox=toolbox, providers=providers), cohort_df


def test_serving_schemas_reexport_copilot_chat_models():
    import final_project.copilot.schemas as copilot_schemas
    import final_project.serving.schemas as serving_schemas

    expected = [
        "ChatMessage",
        "ChatContext",
        "ProviderOverride",
        "ProviderUsed",
        "ProviderAttempt",
        "ToolCallTrace",
        "StructuredTable",
        "StructuredShapDrivers",
        "StructuredWhatIfDelta",
        "StructuredPayload",
        "ChatRequest",
        "ChatResponse",
    ]
    for name in expected:
        assert getattr(serving_schemas, name) is getattr(copilot_schemas, name)


def test_chat_tool_calling_end_to_end_with_fake_provider(client):
    from final_project.copilot.providers import LLMToolCall, ProviderTurnResult

    provider = _FakeChatProvider(
        "gemini",
        responses=[
            ProviderTurnResult(
                text=None,
                tool_calls=[
                    LLMToolCall(id="call-1", name="list_high_risk_customers", args={"limit": 5}),
                    LLMToolCall(id="call-2", name="lookup_customer", args={"customer_id": "HOLDOUT-0001"}),
                ],
            ),
            ProviderTurnResult(
                text="HOLDOUT-0001 is the top priority retention account.",
                tool_calls=[],
            ),
        ],
    )
    service, _ = _build_api_copilot_service(app.state.bundle, [provider])
    app.state.copilot_service = service

    resp = client.post("/chat", json={"message": "Who is our highest-risk customer?"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["provider_used"] == "gemini"
    assert data["reply_markdown"] == "HOLDOUT-0001 is the top priority retention account."
    assert [tc["name"] for tc in data["tool_calls"]] == [
        "list_high_risk_customers",
        "lookup_customer",
    ]
    assert data["fallback_chain_tried"] == [{"provider": "gemini", "status": "ok", "detail": None}]
    assert data["structured_payload"]["table"] is not None
    assert data["structured_payload"]["risk_tier"] in {"Low", "Medium", "High"}


def test_chat_history_truncation_context_and_provider_override(client):
    from final_project.copilot.providers import ProviderTurnResult

    gemini = _FakeChatProvider(
        "gemini",
        responses=[ProviderTurnResult(text="From gemini.", tool_calls=[])],
    )
    groq = _FakeChatProvider(
        "groq",
        responses=[ProviderTurnResult(text="From groq.", tool_calls=[])],
    )
    service, _ = _build_api_copilot_service(app.state.bundle, [gemini, groq])
    app.state.copilot_service = service

    # 12 history turns -> should pass only last 8 turns + 1 current message = 9 messages
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i}"}
        for i in range(12)
    ]
    payload = {
        "message": "Evaluate retention levers for this customer.",
        "history": history,
        "context": {
            "active_page": "Customer triage",
            "selected_customer_id": "HOLDOUT-0001",
        },
        "provider_override": "groq",
    }
    resp = client.post("/chat", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["provider_used"] == "groq"
    assert data["reply_markdown"] == "From groq."
    assert len(gemini.calls) == 0
    assert len(groq.calls) == 1

    sent_messages = groq.calls[0]["messages"]
    assert isinstance(sent_messages, list)
    assert len(sent_messages) == 9
    assert sent_messages[0]["content"] == "Turn 4"
    assert sent_messages[7]["content"] == "Turn 11"
    assert "active_page=Customer triage" in sent_messages[-1]["content"]
    assert "selected_customer_id=HOLDOUT-0001" in sent_messages[-1]["content"]
    assert "Evaluate retention levers for this customer." in sent_messages[-1]["content"]


def test_chat_fail_fast_failover_zero_retries(client):
    from final_project.copilot.providers import (
        ProviderTimeoutError,
        ProviderTurnResult,
        ProviderUnavailableError,
    )

    gemini = _FakeChatProvider("gemini", responses=[ProviderTimeoutError("gemini timed out")])
    openrouter = _FakeChatProvider("openrouter", responses=[ProviderUnavailableError("429 rate limited")])
    groq = _FakeChatProvider("groq", responses=[ProviderTurnResult(text="Groq failover reply.", tool_calls=[])])

    service, _ = _build_api_copilot_service(app.state.bundle, [gemini, openrouter, groq])
    app.state.copilot_service = service

    resp = client.post("/chat", json={"message": "Summarize churn drift."})
    assert resp.status_code == 200
    data = resp.json()
    assert data["provider_used"] == "groq"
    assert data["reply_markdown"] == "Groq failover reply."
    # Zero retries: each provider was called exactly once
    assert len(gemini.calls) == 1
    assert len(openrouter.calls) == 1
    assert len(groq.calls) == 1
    assert [a["provider"] for a in data["fallback_chain_tried"]] == ["gemini", "openrouter", "groq"]
    assert [a["status"] for a in data["fallback_chain_tried"]] == ["timeout", "error", "ok"]


def test_chat_honest_unavailable_200_when_all_providers_fail_or_missing_keys(client):
    from final_project.copilot.providers import ProviderTimeoutError, ProviderUnavailableError

    # 1. All providers fail -> HTTP 200 with provider_used="unavailable" (never 500)
    failing_providers = [
        _FakeChatProvider("gemini", responses=[ProviderTimeoutError("timeout")]),
        _FakeChatProvider("openrouter", responses=[ProviderUnavailableError("503 down")]),
        _FakeChatProvider("groq", responses=[ProviderUnavailableError("429 quota")]),
    ]
    service_fail, _ = _build_api_copilot_service(app.state.bundle, failing_providers)
    app.state.copilot_service = service_fail

    resp_fail = client.post("/chat", json={"message": "Check drift status."})
    assert resp_fail.status_code == 200
    data_fail = resp_fail.json()
    assert data_fail["provider_used"] == "unavailable"
    assert data_fail["tool_calls"] == []
    assert [a["status"] for a in data_fail["fallback_chain_tried"]] == ["timeout", "error", "error"]
    assert "unavailable" in data_fail["reply_markdown"].lower()

    # 2. All providers missing keys -> HTTP 200 with provider_used="unavailable"
    unconfigured_providers = [
        _FakeChatProvider("gemini", configured=False),
        _FakeChatProvider("openrouter", configured=False),
        _FakeChatProvider("groq", configured=False),
    ]
    service_missing, _ = _build_api_copilot_service(app.state.bundle, unconfigured_providers)
    app.state.copilot_service = service_missing

    resp_missing = client.post("/chat", json={"message": "Check drift status."})
    assert resp_missing.status_code == 200
    data_missing = resp_missing.json()
    assert data_missing["provider_used"] == "unavailable"
    assert [a["status"] for a in data_missing["fallback_chain_tried"]] == [
        "skipped_missing_key",
        "skipped_missing_key",
        "skipped_missing_key",
    ]
    assert "GEMINI_API_KEY" in data_missing["reply_markdown"]


@pytest.mark.parametrize(
    "invalid_payload",
    [
        {"message": ""},
        {"message": "   \n\t  "},
        {"message": "Valid question", "context": {"active_page": "Invalid page"}},
        {"message": "Valid question", "provider_override": "openai"},
    ],
)
def test_chat_invalid_input_returns_422(client, invalid_payload):
    resp = client.post("/chat", json=invalid_payload)
    assert resp.status_code == 422


def test_chat_returns_503_when_model_bundle_unloaded(client, monkeypatch, tmp_path):
    empty_models_dir = tmp_path / "empty_models"
    empty_models_dir.mkdir()
    monkeypatch.setenv("CHURN_MODELS_DIR", str(empty_models_dir))
    app.state.bundle = None
    app.state.copilot_service = None

    resp = client.post("/chat", json={"message": "Summarize portfolio."})
    assert resp.status_code == 503
    assert "Model artifact unavailable" in resp.json()["detail"]


@pytest.mark.parametrize(
    "exc",
    [
        FileNotFoundError("X_features.csv not found"),
        ValueError("Corrupted holdout dataset"),
        KeyError("Missing Churn Value column"),
    ],
)
def test_chat_returns_503_when_lazy_copilot_dataset_init_fails(client, monkeypatch, exc):
    def _raise_data_error(*args, **kwargs):
        raise exc

    app.state.copilot_service = None
    monkeypatch.setattr("final_project.copilot.service.load_features_and_target", _raise_data_error)

    resp = client.post("/chat", json={"message": "Summarize portfolio."})
    assert resp.status_code == 503
    assert "Copilot service unavailable" in resp.json()["detail"]


def test_chat_lazy_get_copilot_service_caches_and_reuses_bundle_and_explainer(
    client, synthetic_data_paths, synthetic_simulation_artifacts, monkeypatch
):
    _, _, processed_dir = synthetic_data_paths
    drift_csv, _ = synthetic_simulation_artifacts
    monkeypatch.setenv("CHURN_DATA_DIR", str(processed_dir))
    monkeypatch.setenv("CHURN_RAW_EXCEL", str(processed_dir / "nonexistent_raw.xlsx"))
    monkeypatch.setenv("CHURN_DRIFT_CSV", str(drift_csv))
    # Ensure no live API keys are picked up so chat returns honest unavailable 200
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    app.state.copilot_service = None
    assert app.state.copilot_service is None

    resp1 = client.post("/chat", json={"message": "Check drift status."})
    assert resp1.status_code == 200
    assert resp1.json()["provider_used"] == "unavailable"
    cached_service = app.state.copilot_service
    assert cached_service is not None
    assert app.state.explainer is not None

    # Second call reuses the cached CopilotService instance
    resp2 = client.post("/chat", json={"message": "Check drift status again."})
    assert resp2.status_code == 200
    assert app.state.copilot_service is cached_service
