"""Hermetic test suite for the Operations & Retention Copilot core."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys


def _imported_top_level_modules(file_path: Path) -> set[str]:
    """Return all top-level module names imported in a Python file via AST."""
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def test_analytics_exports_and_no_streamlit_or_mlflow_import() -> None:
    """final_project.analytics exports pure helpers without importing streamlit or mlflow."""
    analytics_path = Path("src/final_project/analytics.py")
    imported = _imported_top_level_modules(analytics_path)
    assert "streamlit" not in imported
    assert "mlflow" not in imported

    code = (
        "import sys; "
        "import final_project.analytics as a; "
        "expected = ["
        "'split_model_holdout', 'calculate_confusion_at_cutoff', "
        "'compute_holdout_financial_impact', 'align_customer_ids', "
        "'decode_encoded_row_to_profile', 'build_scored_holdout_cohort', "
        "'GroundedROIResult', 'compute_grounded_holdout_roi', "
        "'WHAT_IF_LEVERS', 'CONTRACT_OPTIONS', 'YES_NO_OPTIONS', "
        "'PAYMENT_METHOD_OPTIONS', 'SHAPShiftEntry', 'WhatIfResult', "
        "'evaluate_what_if_scenario'"
        "]; "
        "missing = [name for name in expected if not hasattr(a, name)]; "
        "assert not missing, f'Missing exports: {missing}'; "
        "assert 'streamlit' not in sys.modules, 'streamlit must not be imported'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_dashboard_state_reexports_analytics_symbols() -> None:
    """final_project.dashboard.state preserves backwards-compatible re-exports from analytics."""
    import final_project.analytics as analytics
    import final_project.dashboard.state as state

    reexported = [
        "split_model_holdout",
        "calculate_confusion_at_cutoff",
        "compute_holdout_financial_impact",
        "align_customer_ids",
        "decode_encoded_row_to_profile",
        "build_scored_holdout_cohort",
        "GroundedROIResult",
        "compute_grounded_holdout_roi",
        "WHAT_IF_LEVERS",
        "CONTRACT_OPTIONS",
        "YES_NO_OPTIONS",
        "PAYMENT_METHOD_OPTIONS",
        "SHAPShiftEntry",
        "WhatIfResult",
        "evaluate_what_if_scenario",
    ]
    for name in reexported:
        assert getattr(state, name) is getattr(analytics, name), f"{name} mismatch"


def test_copilot_schemas_validation_and_defaults() -> None:
    """Pydantic request/response schemas enforce non-empty messages, literals, and defaults."""
    import pytest
    from pydantic import ValidationError

    from final_project.copilot.schemas import (
        ChatContext,
        ChatMessage,
        ChatRequest,
        ChatResponse,
        ProviderAttempt,
        StructuredPayload,
        StructuredShapDrivers,
        StructuredTable,
        StructuredWhatIfDelta,
        ToolCallTrace,
    )

    req = ChatRequest(message="  Summarize high-risk customers  ")
    assert req.message == "  Summarize high-risk customers  "
    assert req.history == []
    assert req.context == ChatContext(active_page="Executive overview", selected_customer_id=None)
    assert req.provider_override == "auto"

    with pytest.raises(ValidationError):
        ChatRequest(message="")
    with pytest.raises(ValidationError):
        ChatRequest(message="   \n\t  ")
    with pytest.raises(ValidationError):
        ChatRequest(message="hi", provider_override="openai")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ChatContext(active_page="Unknown page")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ChatMessage(role="system", content="not allowed")  # type: ignore[arg-type]

    resp = ChatResponse(
        reply_markdown="Portfolio summary ready.",
        provider_used="gemini",
        fallback_chain_tried=[ProviderAttempt(provider="gemini", status="ok")],
        tool_calls=[
            ToolCallTrace(
                name="get_portfolio_summary",
                args={"targeting_mode": "high_only"},
                summary="High-risk summary",
                duration_ms=12,
            )
        ],
        structured_payload=StructuredPayload(
            risk_tier="High",
            table=StructuredTable(columns=["customer_id"], rows=[["C-1"]]),
            shap_drivers=StructuredShapDrivers(
                risk_drivers=[{"feature": "Contract", "shap": 0.15}],
                protective_factors=[{"feature": "Tenure Months", "shap": -0.08}],
            ),
            what_if_delta=StructuredWhatIfDelta(
                before_prob=0.72,
                after_prob=0.31,
                delta_pp=-41.0,
                before_tier="High",
                after_tier="Medium",
            ),
        ),
    )
    assert resp.provider_used == "gemini"
    assert resp.structured_payload.risk_tier == "High"
    assert resp.structured_payload.what_if_delta is not None
    assert resp.structured_payload.what_if_delta.delta_pp == -41.0


def _build_hermetic_toolbox(include_drift: bool = True):
    """Build a fast, hermetic CopilotToolbox backed by a small trained RandomForest."""
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier

    from final_project.analytics import build_scored_holdout_cohort
    from final_project.copilot.tools import CopilotToolbox
    from final_project.registry import ModelBundle, ModelMetadata
    from final_project.serving.adapter import encode_raw_profile

    profiles = [
        {
            "gender": "Male",
            "senior_citizen": "Yes",
            "partner": "No",
            "dependents": "No",
            "tenure_months": 2.0,
            "phone_service": "Yes",
            "multiple_lines": "No",
            "internet_service": "Fiber optic",
            "online_security": "No",
            "online_backup": "No",
            "device_protection": "No",
            "tech_support": "No",
            "streaming_tv": "Yes",
            "streaming_movies": "Yes",
            "contract": "Month-to-month",
            "paperless_billing": "Yes",
            "payment_method": "Electronic check",
            "monthly_charges": 99.5,
            "total_charges": 199.0,
            "cltv": 2400.0,
        },
        {
            "gender": "Female",
            "senior_citizen": "No",
            "partner": "No",
            "dependents": "No",
            "tenure_months": 6.0,
            "phone_service": "Yes",
            "multiple_lines": "Yes",
            "internet_service": "Fiber optic",
            "online_security": "No",
            "online_backup": "Yes",
            "device_protection": "No",
            "tech_support": "No",
            "streaming_tv": "No",
            "streaming_movies": "Yes",
            "contract": "Month-to-month",
            "paperless_billing": "Yes",
            "payment_method": "Electronic check",
            "monthly_charges": 85.0,
            "total_charges": 510.0,
            "cltv": 3100.0,
        },
        {
            "gender": "Female",
            "senior_citizen": "No",
            "partner": "Yes",
            "dependents": "Yes",
            "tenure_months": 60.0,
            "phone_service": "Yes",
            "multiple_lines": "Yes",
            "internet_service": "DSL",
            "online_security": "Yes",
            "online_backup": "Yes",
            "device_protection": "Yes",
            "tech_support": "Yes",
            "streaming_tv": "No",
            "streaming_movies": "No",
            "contract": "Two year",
            "paperless_billing": "No",
            "payment_method": "Credit card (automatic)",
            "monthly_charges": 55.0,
            "total_charges": 3300.0,
            "cltv": 5400.0,
        },
        {
            "gender": "Male",
            "senior_citizen": "No",
            "partner": "Yes",
            "dependents": "No",
            "tenure_months": 36.0,
            "phone_service": "Yes",
            "multiple_lines": "No",
            "internet_service": "DSL",
            "online_security": "Yes",
            "online_backup": "No",
            "device_protection": "Yes",
            "tech_support": "Yes",
            "streaming_tv": "No",
            "streaming_movies": "No",
            "contract": "One year",
            "paperless_billing": "No",
            "payment_method": "Bank transfer (automatic)",
            "monthly_charges": 62.0,
            "total_charges": 2232.0,
            "cltv": 4600.0,
        },
    ]
    base_X = pd.concat([encode_raw_profile(p) for p in profiles], ignore_index=True)
    # Repeat slightly to give RandomForest clean class separation
    X_train = pd.concat([base_X] * 8, ignore_index=True)
    y_train = pd.Series([1, 1, 0, 0] * 8, name="Churn Value")

    clf = RandomForestClassifier(n_estimators=20, random_state=42)
    clf.fit(X_train, y_train)

    metadata = ModelMetadata(
        algorithm="RandomForestClassifier",
        optimal_threshold=0.20,
        holdout_roc_auc=0.85,
        holdout_pr_auc=0.65,
        holdout_brier_score=0.14,
        cv_auc_mean=0.84,
        cv_auc_std=0.01,
        features=list(base_X.columns),
        test_samples=len(base_X),
        feature_count=len(base_X.columns),
    )
    bundle = ModelBundle(model=clf, metadata=metadata)
    y_test = pd.Series([1, 1, 0, 0], name="Churn Value")
    # Pass non-existent raw_excel_path so deterministic HOLDOUT-0001..0004 IDs are used
    cohort_df = build_scored_holdout_cohort(
        bundle, base_X, y_test, raw_excel_path=Path("nonexistent_raw.xlsx")
    )

    drift_df = None
    feature_psi_df = None
    if include_drift:
        drift_df = pd.DataFrame(
            [
                {
                    "week": 4,
                    "n_labeled": 1065,
                    "psi_mean": 0.0046,
                    "psi_max": 0.0433,
                    "psi_status": "Stable",
                    "never_retrain_auc_reference": 0.8308,
                    "never_retrain_auc_live": 0.8587,
                    "retrain_model_auc_recent": 0.8587,
                    "best_retrain_auc": 0.8587,
                    "retrained": False,
                    "trigger_reason": "monitoring",
                },
                {
                    "week": 7,
                    "n_labeled": 2805,
                    "psi_mean": 0.1666,
                    "psi_max": 2.7539,
                    "psi_status": "Significant Shift (Drift Detected)",
                    "never_retrain_auc_reference": 0.8308,
                    "never_retrain_auc_live": 0.7720,
                    "retrain_model_auc_recent": 0.7720,
                    "best_retrain_auc": 0.8587,
                    "retrained": True,
                    "trigger_reason": "performance decay: recent AUC 0.7720 < best 0.8587 - 0.05",
                },
                {
                    "week": 8,
                    "n_labeled": 3385,
                    "psi_mean": 0.1663,
                    "psi_max": 2.7275,
                    "psi_status": "Significant Shift (Drift Detected)",
                    "never_retrain_auc_reference": 0.8308,
                    "never_retrain_auc_live": 0.8122,
                    "retrain_model_auc_recent": 0.8358,
                    "best_retrain_auc": 0.8587,
                    "retrained": False,
                    "trigger_reason": "monitoring",
                },
            ]
        )
        feature_psi_df = pd.DataFrame(
            {"Week 7": [2.75, 0.42], "Week 8": [2.72, 0.40]},
            index=["Tenure Months", "Monthly Charges"],
        )

    toolbox = CopilotToolbox(
        bundle=bundle,
        cohort_df=cohort_df,
        X_test=base_X,
        y_test=y_test,
        drift_df=drift_df,
        feature_psi_df=feature_psi_df,
    )
    return toolbox, cohort_df, base_X


def test_tool_registry_adapters_gemini_and_openai() -> None:
    """All 6 tools are defined once and adapt cleanly to Gemini FunctionDeclarations and OpenAI tools."""
    from google.genai import types

    from final_project.copilot.tools import (
        TOOL_DEFINITIONS,
        to_gemini_function_declarations,
        to_openai_tools,
    )

    expected_names = {
        "get_portfolio_summary",
        "list_high_risk_customers",
        "lookup_customer",
        "explain_customer",
        "simulate_what_if",
        "get_drift_and_model_status",
    }
    assert len(TOOL_DEFINITIONS) == 6
    assert {td.name for td in TOOL_DEFINITIONS} == expected_names

    gemini_decls = to_gemini_function_declarations()
    assert len(gemini_decls) == 6
    for decl in gemini_decls:
        assert isinstance(decl, types.FunctionDeclaration)
        assert decl.name in expected_names
        assert isinstance(decl.parameters_json_schema, dict)
        assert decl.parameters_json_schema["type"] == "object"

    openai_tools = to_openai_tools()
    assert len(openai_tools) == 6
    for tool in openai_tools:
        assert tool["type"] == "function"
        fn = tool["function"]
        assert fn["name"] in expected_names
        assert isinstance(fn["description"], str) and fn["description"]
        assert fn["parameters"]["type"] == "object"


def test_copilot_toolbox_all_six_tools_and_read_only_non_mutation() -> None:
    """All 6 read-only tools return grounded results, handle edge cases, and never mutate inputs."""
    from final_project.copilot.tools import extract_structured_payload

    toolbox, cohort_df, X_test = _build_hermetic_toolbox(include_drift=True)
    cohort_snapshot = cohort_df.copy(deep=True)
    X_snapshot = X_test.copy(deep=True)

    # 1. get_portfolio_summary
    portfolio, p_summary = toolbox.execute_tool("get_portfolio_summary", {"targeting_mode": "high_only"})
    assert portfolio["holdout_size"] == 4
    assert portfolio["targeted_count"] >= 1
    assert "tier_counts" in portfolio
    assert "optimal_cutoff" in portfolio
    assert p_summary

    # 2. list_high_risk_customers (clamped 1..25)
    listed, _ = toolbox.execute_tool("list_high_risk_customers", {"limit": 100, "contract": "Month-to-month"})
    assert listed["limit_applied"] == 25
    assert listed["returned_count"] == 2
    assert all(c["contract"] == "Month-to-month" for c in listed["customers"])

    listed_low, _ = toolbox.execute_tool("list_high_risk_customers", {"limit": 0})
    assert listed_low["limit_applied"] == 1
    assert listed_low["returned_count"] == 1

    # 3. lookup_customer (found & not found)
    top_cid = listed["customers"][0]["customer_id"]
    found, _ = toolbox.execute_tool("lookup_customer", {"customer_id": top_cid})
    assert found["found"] is True
    assert found["customer_id"] == top_cid
    assert found["risk_tier"] in {"Low", "Medium", "High"}
    assert "playbook" in found

    missing, _ = toolbox.execute_tool("lookup_customer", {"customer_id": "DOES-NOT-EXIST"})
    assert missing["found"] is False

    # 4. explain_customer
    explained, _ = toolbox.execute_tool("explain_customer", {"customer_id": top_cid, "top_n": 3})
    assert explained["found"] is True
    assert "risk_drivers" in explained and "protective_factors" in explained
    assert len(explained["risk_drivers"]) <= 3
    assert len(explained["protective_factors"]) <= 3

    # 5. simulate_what_if (valid + invalid lever + invalid customer)
    what_if, _ = toolbox.execute_tool(
        "simulate_what_if",
        {
            "customer_id": top_cid,
            "contract": "Two year",
            "tech_support": "Yes",
            "online_security": "Yes",
            "payment_method": "Credit card (automatic)",
            "monthly_charges": 55.0,
        },
    )
    assert "error" not in what_if
    assert "before_prob" in what_if and "after_prob" in what_if and "delta_pp" in what_if
    assert len(what_if["top_shap_shifts"]) <= 3

    bad_lever, _ = toolbox.execute_tool(
        "simulate_what_if",
        {"customer_id": top_cid, "contract": "Five year"},
    )
    assert "error" in bad_lever

    bad_cust, _ = toolbox.execute_tool(
        "simulate_what_if",
        {"customer_id": "NOPE-9999", "contract": "Two year"},
    )
    assert bad_cust.get("found") is False or "error" in bad_cust

    # 6. get_drift_and_model_status (with drift data & without drift data)
    status, _ = toolbox.execute_tool("get_drift_and_model_status", {})
    assert status["drift_data_available"] is True
    assert status["champion"]["algorithm"] == "RandomForestClassifier"
    assert status["cost_matrix"] == {"cost_fn": 200.0, "cost_fp": 20.0}
    assert status["live_auc"]["latest_retrain_live_auc"] == 0.8358
    assert status["live_auc"]["latest_never_retrain_live_auc"] == 0.8122
    assert len(status["retraining_history"]) == 1
    assert status["retraining_history"][0]["week"] == 7

    no_drift_toolbox, _, _ = _build_hermetic_toolbox(include_drift=False)
    no_drift_status, _ = no_drift_toolbox.execute_tool("get_drift_and_model_status", {})
    assert no_drift_status["drift_data_available"] is False

    # Structured payload extraction
    payload = extract_structured_payload(
        [
            ("list_high_risk_customers", listed),
            ("explain_customer", explained),
            ("simulate_what_if", what_if),
        ]
    )
    assert payload.table is not None and len(payload.table.rows) == 2
    assert payload.shap_drivers is not None
    assert payload.what_if_delta is not None
    assert payload.risk_tier in {"Low", "Medium", "High"}

    # Strictly read-only: DataFrames were never mutated
    import pandas.testing as pdt

    pdt.assert_frame_equal(cohort_df, cohort_snapshot)
    pdt.assert_frame_equal(X_test, X_snapshot)


def test_gemini_provider_timeout_ms_and_multiturn_tool_calls() -> None:
    """GeminiProvider configures HttpOptions timeout in milliseconds and handles multi-turn tool calls."""
    from types import SimpleNamespace

    from google.genai import types

    from final_project.copilot.providers import GeminiProvider

    captured: dict[str, object] = {}

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            fc = SimpleNamespace(name="lookup_customer", args={"customer_id": "HOLDOUT-0001"}, id="g-1")
            part = SimpleNamespace(text=None, function_call=fc)
            cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
            return SimpleNamespace(candidates=[cand], text=None, function_calls=[fc])

    class FakeClient:
        def __init__(self, *, api_key, http_options):
            captured["api_key"] = api_key
            captured["http_options"] = http_options
            self.models = FakeModels()

    provider = GeminiProvider(api_key="test-gemini-key", client_factory=FakeClient)
    assert provider.is_configured() is True

    messages = [
        {"role": "user", "content": "Check HOLDOUT-0001"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call-0", "name": "lookup_customer", "args": {"customer_id": "HOLDOUT-0001"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-0",
            "tool_name": "lookup_customer",
            "content": {"found": True, "risk_tier": "High"},
        },
    ]
    turn = provider.complete_turn("System prompt", messages, timeout_seconds=12.0)

    http_opts = captured["http_options"]
    assert isinstance(http_opts, types.HttpOptions)
    assert http_opts.timeout == 12000  # milliseconds, NOT seconds
    assert captured["model"] == "gemini-2.5-flash"

    contents = captured["contents"]
    assert isinstance(contents, list)
    assert len(contents) == 3
    assert all(isinstance(c, types.Content) for c in contents)
    assert contents[1].parts[0].function_call is not None
    assert contents[2].parts[0].function_response is not None

    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].name == "lookup_customer"
    assert turn.tool_calls[0].args == {"customer_id": "HOLDOUT-0001"}


def test_openrouter_and_groq_providers_payloads_headers_and_zero_retries() -> None:
    """OpenRouter sends required headers; Groq omits messages[].name, uses compact JSON, and never retries."""
    import json

    import httpx
    import pytest

    from final_project.copilot.providers import (
        GroqProvider,
        OpenRouterProvider,
        ProviderTimeoutError,
        ProviderUnavailableError,
    )

    # 1. OpenRouter happy path + headers check
    or_requests: list[httpx.Request] = []

    def or_handler(request: httpx.Request) -> httpx.Response:
        or_requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Grounded summary.",
                            "tool_calls": None,
                        }
                    }
                ]
            },
        )

    or_provider = OpenRouterProvider(
        api_key="test-or-key",
        transport=httpx.MockTransport(or_handler),
    )
    or_turn = or_provider.complete_turn(
        "System prompt",
        [{"role": "user", "content": "Hello"}],
        timeout_seconds=10.0,
    )
    assert or_turn.text == "Grounded summary."
    assert len(or_requests) == 1
    assert or_requests[0].headers.get("HTTP-Referer")
    assert or_requests[0].headers.get("X-OpenRouter-Title")

    # 2. Groq payload omits messages[].name and compacts tool JSON
    groq_requests: list[httpx.Request] = []

    def groq_handler(request: httpx.Request) -> httpx.Response:
        groq_requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "groq_call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "lookup_customer",
                                        "arguments": '{"customer_id":"HOLDOUT-0001"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    groq_provider = GroqProvider(
        api_key="test-groq-key",
        transport=httpx.MockTransport(groq_handler),
    )
    groq_messages = [
        {"role": "user", "content": "Check customer"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "name": "lookup_customer", "args": {"customer_id": "HOLDOUT-0001"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "tool_name": "lookup_customer",
            "content": {"found": True, "churn_prob": 0.81},
        },
    ]
    groq_turn = groq_provider.complete_turn("System prompt", groq_messages, timeout_seconds=10.0)
    assert len(groq_turn.tool_calls) == 1
    assert groq_turn.tool_calls[0].name == "lookup_customer"
    assert len(groq_requests) == 1

    sent_body = json.loads(groq_requests[0].content.decode("utf-8"))
    for msg in sent_body["messages"]:
        assert "name" not in msg, f"Groq rejects messages[].name; found in {msg}"
    tool_msg = [m for m in sent_body["messages"] if m["role"] == "tool"][0]
    # Compact JSON has no ': ' or ', ' whitespace
    assert tool_msg["content"] == '{"found":true,"churn_prob":0.81}'

    # 3. 0 retries on 429, 503, and timeout
    for status_code in (429, 503):
        attempts = 0

        def err_handler(request: httpx.Request, code: int = status_code) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(code, json={"error": "rate_limited_or_down"})

        p = GroqProvider(api_key="k", transport=httpx.MockTransport(err_handler))
        with pytest.raises(ProviderUnavailableError):
            p.complete_turn("sys", [{"role": "user", "content": "hi"}], timeout_seconds=5.0)
        assert attempts == 1

    timeout_attempts = 0

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        nonlocal timeout_attempts
        timeout_attempts += 1
        raise httpx.ReadTimeout("timed out")

    p_timeout = OpenRouterProvider(api_key="k", transport=httpx.MockTransport(timeout_handler))
    with pytest.raises(ProviderTimeoutError):
        p_timeout.complete_turn("sys", [{"role": "user", "content": "hi"}], timeout_seconds=5.0)
    assert timeout_attempts == 1


class _StubProvider:
    """Deterministic in-memory LLMProvider stub for hermetic CopilotService tests."""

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


def test_copilot_service_multi_round_tools_history_truncation_and_cap() -> None:
    """CopilotService executes multi-round tool calls, truncates history to 8 turns, and caps tool rounds at 4."""
    from final_project.copilot.providers import LLMToolCall, ProviderTurnResult
    from final_project.copilot.schemas import ChatContext, ChatMessage, ChatRequest
    from final_project.copilot.service import CopilotService

    toolbox, cohort_df, _ = _build_hermetic_toolbox(include_drift=True)
    top_cid = str(cohort_df.iloc[0]["customer_id"])

    # 1. Multi-round tool call + 8-turn history truncation + structured payload
    stub = _StubProvider(
        "gemini",
        responses=[
            ProviderTurnResult(
                text=None,
                tool_calls=[LLMToolCall(id="t1", name="lookup_customer", args={"customer_id": top_cid})],
            ),
            ProviderTurnResult(
                text=None,
                tool_calls=[
                    LLMToolCall(id="t2", name="explain_customer", args={"customer_id": top_cid, "top_n": 3}),
                    LLMToolCall(
                        id="t3",
                        name="simulate_what_if",
                        args={"customer_id": top_cid, "contract": "Two year"},
                    ),
                ],
            ),
            ProviderTurnResult(
                text=f"Customer {top_cid} is grounded and evaluated.",
                tool_calls=[],
            ),
        ],
    )
    service = CopilotService(toolbox=toolbox, providers=[stub])
    long_history = [
        ChatMessage(role="user" if i % 2 == 0 else "assistant", content=f"Turn {i}")
        for i in range(12)
    ]
    req = ChatRequest(
        message="Explain and simulate Two year contract for this account.",
        history=long_history,
        context=ChatContext(active_page="Customer triage", selected_customer_id=top_cid),
    )
    resp = service.chat(req)

    assert resp.provider_used == "gemini"
    assert resp.reply_markdown == f"Customer {top_cid} is grounded and evaluated."
    assert len(resp.tool_calls) == 3
    assert [tc.name for tc in resp.tool_calls] == [
        "lookup_customer",
        "explain_customer",
        "simulate_what_if",
    ]
    assert resp.structured_payload.shap_drivers is not None
    assert resp.structured_payload.what_if_delta is not None
    assert resp.structured_payload.risk_tier in {"Low", "Medium", "High"}

    # First call should have only the last 8 history turns + 1 current user message = 9 messages
    first_call_msgs = stub.calls[0]["messages"]
    assert isinstance(first_call_msgs, list)
    assert len(first_call_msgs) == 9
    assert first_call_msgs[0]["content"] == "Turn 4"
    assert top_cid in first_call_msgs[-1]["content"]
    assert "Customer triage" in first_call_msgs[-1]["content"]

    # 2. Enforce 4-round tool cap even if model keeps asking for tools
    endless_tool_turns = [
        ProviderTurnResult(
            text=None,
            tool_calls=[LLMToolCall(id=f"loop_{i}", name="get_drift_and_model_status", args={})],
        )
        for i in range(8)
    ]
    cap_stub = _StubProvider("gemini", responses=endless_tool_turns)
    cap_service = CopilotService(toolbox=toolbox, providers=[cap_stub], max_tool_rounds=4)
    cap_resp = cap_service.chat(ChatRequest(message="Check drift repeatedly"))
    assert cap_resp.provider_used == "gemini"
    assert len(cap_resp.tool_calls) == 4
    assert cap_resp.reply_markdown


def test_copilot_service_failover_override_and_honest_unavailable() -> None:
    """CopilotService fails fast across providers (0 retries), respects provider_override, and returns honest unavailable."""
    from final_project.copilot.providers import (
        ProviderTimeoutError,
        ProviderTurnResult,
        ProviderUnavailableError,
    )
    from final_project.copilot.schemas import ChatRequest
    from final_project.copilot.service import CopilotService

    toolbox, _, _ = _build_hermetic_toolbox(include_drift=True)

    # 1. Failover chain: skipped_missing_key -> timeout -> ok (0 retries)
    p_gemini = _StubProvider("gemini", configured=False)
    p_openrouter = _StubProvider("openrouter", configured=True, responses=[ProviderTimeoutError("12s timeout")])
    p_groq = _StubProvider("groq", configured=True, responses=[ProviderTurnResult(text="Groq reply.", tool_calls=[])])

    service = CopilotService(toolbox=toolbox, providers=[p_gemini, p_openrouter, p_groq])
    resp = service.chat(ChatRequest(message="Summarize risk"))
    assert resp.provider_used == "groq"
    assert resp.reply_markdown == "Groq reply."
    assert len(p_gemini.calls) == 0
    assert len(p_openrouter.calls) == 1
    assert len(p_groq.calls) == 1
    assert [(a.provider, a.status) for a in resp.fallback_chain_tried] == [
        ("gemini", "skipped_missing_key"),
        ("openrouter", "timeout"),
        ("groq", "ok"),
    ]

    # 2. provider_override restricts to ONLY the requested provider
    p_gemini_ok = _StubProvider("gemini", configured=True, responses=[ProviderTurnResult(text="Gemini", tool_calls=[])])
    p_groq_err = _StubProvider("groq", configured=True, responses=[ProviderUnavailableError("HTTP 429")])
    svc_override = CopilotService(toolbox=toolbox, providers=[p_gemini_ok, p_groq_err])
    resp_override = svc_override.chat(ChatRequest(message="Hi", provider_override="groq"))
    assert resp_override.provider_used == "unavailable"
    assert len(p_gemini_ok.calls) == 0
    assert len(p_groq_err.calls) == 1
    assert [(a.provider, a.status) for a in resp_override.fallback_chain_tried] == [
        ("groq", "error"),
    ]

    # 3. All providers missing keys -> honest unavailable (no local intent router)
    svc_unavail = CopilotService(
        toolbox=toolbox,
        providers=[
            _StubProvider("gemini", configured=False),
            _StubProvider("openrouter", configured=False),
            _StubProvider("groq", configured=False),
        ],
    )
    resp_unavail = svc_unavail.chat(ChatRequest(message="Who are the top 5 high-risk customers?"))
    assert resp_unavail.provider_used == "unavailable"
    assert resp_unavail.tool_calls == []
    assert "unavailable" in resp_unavail.reply_markdown.lower() or "api key" in resp_unavail.reply_markdown.lower()
    assert len(resp_unavail.fallback_chain_tried) == 3


def test_copilot_package_never_imports_streamlit_or_mlflow_and_default_factory() -> None:
    """No copilot module imports streamlit or mlflow, and create_default_copilot_service works cleanly."""
    copilot_dir = Path("src/final_project/copilot")
    py_files = sorted(copilot_dir.glob("*.py"))
    assert py_files, "Expected python modules under src/final_project/copilot/"
    for py_file in py_files:
        imported = _imported_top_level_modules(py_file)
        assert "streamlit" not in imported, f"streamlit imported in {py_file}"
        assert "mlflow" not in imported, f"mlflow imported in {py_file}"

    code = (
        "import sys; "
        "import final_project.copilot as c; "
        "assert hasattr(c, 'CopilotService'); "
        "assert hasattr(c, 'create_default_copilot_service'); "
        "assert 'streamlit' not in sys.modules, 'streamlit must not be imported'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_toolbox_execute_tool_catches_malformed_args_without_raising() -> None:
    """Malformed LLM tool arguments return a clean error dict and summary instead of raising."""
    toolbox, _, _ = _build_hermetic_toolbox(include_drift=True)

    result, summary = toolbox.execute_tool(
        "list_high_risk_customers",
        {"min_monthly_charges": "not-a-number"},
    )
    assert "error" in result
    assert "list_high_risk_customers" in result["error"]
    assert summary


def test_system_prompt_explicitly_bans_glossary_avoid_synonyms() -> None:
    """SYSTEM_PROMPT explicitly instructs the model to avoid banned GLOSSARY.md synonyms."""
    from final_project.copilot.service import SYSTEM_PROMPT

    lower_prompt = SYSTEM_PROMPT.lower()
    for banned in (
        "attrition",
        "turnover",
        "cancellation",
        "lost customer",
        "defector",
        "feature drift",
        "data drift",
        "model decay",
        "label delay",
        "in-sample auc",
        "risk bucket",
        "customer chatbot",
        "smote",
    ):
        assert banned in lower_prompt, f"SYSTEM_PROMPT should explicitly ban '{banned}'"
    assert "avoid" in lower_prompt or "never use" in lower_prompt


def test_unavailable_reply_always_lists_provider_statuses_and_env_vars() -> None:
    """Unavailable reply_markdown lists both provider statuses and env vars in all failure modes."""
    from final_project.copilot.providers import ProviderUnavailableError
    from final_project.copilot.schemas import ChatRequest
    from final_project.copilot.service import CopilotService

    toolbox, _, _ = _build_hermetic_toolbox(include_drift=True)
    env_vars = ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY")

    # Case 1: All providers missing API keys
    svc_missing = CopilotService(
        toolbox=toolbox,
        providers=[
            _StubProvider("gemini", configured=False),
            _StubProvider("openrouter", configured=False),
            _StubProvider("groq", configured=False),
        ],
    )
    resp_missing = svc_missing.chat(ChatRequest(message="Summarize risk"))
    assert resp_missing.provider_used == "unavailable"
    for var in env_vars:
        assert var in resp_missing.reply_markdown
    assert "gemini: skipped_missing_key" in resp_missing.reply_markdown
    assert "openrouter: skipped_missing_key" in resp_missing.reply_markdown
    assert "groq: skipped_missing_key" in resp_missing.reply_markdown

    # Case 2: Configured provider fails with error
    svc_error = CopilotService(
        toolbox=toolbox,
        providers=[
            _StubProvider("gemini", configured=True, responses=[ProviderUnavailableError("HTTP 503")]),
            _StubProvider("openrouter", configured=False),
            _StubProvider("groq", configured=True, responses=[ProviderUnavailableError("HTTP 429")]),
        ],
    )
    resp_error = svc_error.chat(ChatRequest(message="Summarize risk"))
    assert resp_error.provider_used == "unavailable"
    for var in env_vars:
        assert var in resp_error.reply_markdown
    assert "gemini: error" in resp_error.reply_markdown
    assert "openrouter: skipped_missing_key" in resp_error.reply_markdown
    assert "groq: error" in resp_error.reply_markdown


def test_provider_errors_sanitize_raw_upstream_response_body() -> None:
    """Provider errors expose concise status/type details without leaking raw upstream bodies."""
    import httpx
    import pytest

    from final_project.copilot.providers import (
        GeminiProvider,
        GroqProvider,
        ProviderTimeoutError,
        ProviderUnavailableError,
    )

    secret_body = '{"error": {"message": "internal-upstream-secret-token-xyz123"}}'

    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text=secret_body)

    groq = GroqProvider(api_key="test-key", transport=httpx.MockTransport(err_handler))
    with pytest.raises(ProviderUnavailableError) as exc_info:
        groq.complete_turn("sys", [{"role": "user", "content": "hi"}], timeout_seconds=5.0)
    assert "HTTP 503" in str(exc_info.value)
    assert "internal-upstream-secret-token-xyz123" not in str(exc_info.value)

    class _BoomModels:
        def generate_content(self, *, model, contents, config):
            raise RuntimeError("raw-upstream-gemini-secret-abc999")

    class _BoomClient:
        def __init__(self, *, api_key, http_options):
            self.models = _BoomModels()

    gemini = GeminiProvider(api_key="test-key", client_factory=_BoomClient)
    with pytest.raises(ProviderUnavailableError) as gemini_exc:
        gemini.complete_turn("sys", [{"role": "user", "content": "hi"}], timeout_seconds=5.0)
    assert "RuntimeError" in str(gemini_exc.value)
    assert "raw-upstream-gemini-secret-abc999" not in str(gemini_exc.value)

    class _DeadlineModels:
        def generate_content(self, *, model, contents, config):
            raise RuntimeError("504 deadline exceeded raw-secret-deadline")

    class _DeadlineClient:
        def __init__(self, *, api_key, http_options):
            self.models = _DeadlineModels()

    gemini_timeout = GeminiProvider(api_key="test-key", client_factory=_DeadlineClient)
    with pytest.raises(ProviderTimeoutError) as timeout_exc:
        gemini_timeout.complete_turn("sys", [{"role": "user", "content": "hi"}], timeout_seconds=5.0)
    assert "raw-secret-deadline" not in str(timeout_exc.value)





