"""Operations & Retention Copilot drawer, header controls, and API/in-process dispatch."""

from __future__ import annotations

from collections.abc import Callable
import json
import logging
import os
from typing import Any, Literal, cast

import httpx
import pandas as pd
import plotly.graph_objects as go
from pydantic import ValidationError
import streamlit as st

from final_project.copilot.schemas import (
    ChatContext,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ProviderOverride,
    StructuredShapDrivers,
    StructuredTable,
    StructuredWhatIfDelta,
)
from final_project.copilot.service import CopilotService
from final_project.copilot.tools import CopilotToolbox
from final_project.dashboard.state import (
    load_drift_metrics,
    load_feature_psi_matrix,
    load_model_bundle,
    load_scored_holdout_cohort,
    load_shap_explainer,
)
from final_project.dashboard.styles import (
    COLORS,
    RISK_BADGE_COLORS,
    format_pp_delta,
    format_prob,
    style_plotly_figure,
)

logger = logging.getLogger(__name__)

DEFAULT_CUSTOMER_ID = "4873-ILOLJ"

_VALID_PAGES: set[str] = {
    "Executive overview",
    "Customer triage",
    "Model & drift ops",
}

PROVIDER_LABELS: dict[str, str] = {
    "gemini": "Gemini 2.5 Flash",
    "openrouter": "OpenRouter",
    "groq": "Groq",
    "unavailable": "Unavailable",
}

PROVIDER_BADGE_COLORS: dict[str, str] = {
    "gemini": "blue",
    "openrouter": "violet",
    "groq": "green",
    "unavailable": "orange",
}

PROVIDER_OVERRIDE_OPTIONS: dict[str, str] = {
    "Auto": "auto",
    "Gemini 2.5 Flash": "gemini",
    "OpenRouter": "openrouter",
    "Groq": "groq",
}

_OVERRIDE_VALUE_TO_LABEL: dict[str, str] = {
    val: label for label, val in PROVIDER_OVERRIDE_OPTIONS.items()
}


def get_api_base_url(api_url: str | None = None) -> str:
    """Resolve the FastAPI base URL from explicit override or CHURN_API_URL."""
    raw = api_url if api_url is not None else os.getenv("CHURN_API_URL", "http://127.0.0.1:8000")
    return raw.rstrip("/")


def _page_slug(active_page: str) -> str:
    """Convert an active page title to a stable widget key slug."""
    return "".join(ch if ch.isalnum() else "_" for ch in active_page.lower()).strip("_")


def get_starter_prompts(
    active_page: str,
    selected_customer_id: str | None = None,
) -> list[str]:
    """Return 4 page-aware starter prompts for the active dashboard view."""
    if active_page == "Customer triage":
        cid = (selected_customer_id or "").strip() or DEFAULT_CUSTOMER_ID
        return [
            f"Explain why {cid} is at risk",
            f"What if we move {cid} to a One-year contract with Online Security?",
            "Show the top 5 highest-risk month-to-month accounts",
            f"Draft a retention action summary for {cid}",
        ]
    if active_page == "Model & drift ops":
        return [
            "Why did the Performance Decay Trigger fire and when?",
            "Compare Live AUC against the never-retrain baseline",
            "Which features showed the highest PSI shift at drift onset?",
            "Summarize the production champion model and Cost-Optimal Cutoff",
        ]
    return [
        "Summarize holdout portfolio risk and net ROI",
        "Which contract segment has the highest churn exposure?",
        "Compare ROI for targeting High-risk only vs. High + Medium",
        "What is our current model health and drift status?",
    ]


@st.cache_data(ttl=15, show_spinner=False)
def probe_api_connected(api_url: str | None = None) -> bool:
    """Probe the local FastAPI service via /ready with a /health fallback."""
    base = get_api_base_url(api_url)
    for path in ("/ready", "/health"):
        try:
            resp = httpx.get(f"{base}{path}", timeout=0.6)
            if resp.status_code == 200:
                return True
        except httpx.RequestError as exc:
            logger.debug("Copilot API probe failed for %s%s: %s", base, path, exc)
    return False


@st.cache_resource(show_spinner=False)
def get_in_process_copilot_service() -> CopilotService:
    """Construct and cache a CopilotService backed by the dashboard's cached artifacts."""
    bundle = load_model_bundle()
    cohort_df, X_test, y_test, _ = load_scored_holdout_cohort()
    explainer = load_shap_explainer()
    drift_df = load_drift_metrics()
    feature_psi_df = load_feature_psi_matrix()

    toolbox = CopilotToolbox(
        bundle=bundle,
        cohort_df=cohort_df,
        X_test=X_test,
        y_test=y_test,
        explainer=explainer,
        drift_df=drift_df if not drift_df.empty else None,
        feature_psi_df=feature_psi_df if not feature_psi_df.empty else None,
    )
    return CopilotService(toolbox=toolbox)


def dispatch_copilot_turn(
    request: ChatRequest,
    *,
    use_api: bool,
    api_url: str,
    service: CopilotService | None = None,
) -> ChatResponse:
    """Send a copilot turn to POST /chat when connected, falling back transparently in-process."""
    if use_api:
        endpoint = f"{api_url.rstrip('/')}/chat"
        try:
            resp = httpx.post(endpoint, json=request.model_dump(), timeout=30.0)
            if resp.status_code == 200:
                return ChatResponse.model_validate(resp.json())
            logger.debug(
                "Copilot API returned HTTP %s from %s; falling back to in-process service.",
                resp.status_code,
                endpoint,
            )
        except (httpx.RequestError, ValidationError, ValueError, TypeError) as exc:
            logger.debug("Copilot API request failed (%s); falling back to in-process service.", exc)

    active_service = service if service is not None else get_in_process_copilot_service()
    return active_service.chat(request)


def _build_inline_shap_figure(shap_drivers: StructuredShapDrivers) -> tuple[go.Figure, str]:
    """Build a compact light-mode horizontal SHAP attribution chart and grounded alt text."""
    entries: list[tuple[str, float]] = []
    for item in reversed(shap_drivers.protective_factors[:5]):
        entries.append((str(item.get("feature", "Factor")), float(item.get("shap", 0.0))))
    for item in shap_drivers.risk_drivers[:5]:
        entries.append((str(item.get("feature", "Factor")), float(item.get("shap", 0.0))))

    if not entries:
        entries = [("Baseline prior", 0.0)]

    names = [name for name, _ in entries]
    values = [val for _, val in entries]
    bar_colors = [COLORS["danger"] if val >= 0 else COLORS["success"] for val in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=bar_colors,
            hovertemplate="<b>%{y}</b>: %{x:+.3f}<extra></extra>",
        )
    )
    style_plotly_figure(fig, height=240)
    fig.update_layout(
        margin={"l": 120, "r": 16, "t": 16, "b": 32},
        xaxis_title="SHAP contribution (probability space)",
        yaxis_title="",
        showlegend=False,
    )
    top_feature = names[-1]
    alt_text = (
        f"Horizontal SHAP attribution bar chart showing {len(entries)} churn risk drivers "
        f"and protective factors; leading factor is {top_feature}."
    )
    return fig, alt_text


def _render_structured_table(table: StructuredTable) -> None:
    """Render a compact dataframe for a structured copilot table payload."""
    if not table.columns:
        return
    df = pd.DataFrame(table.rows, columns=table.columns)
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        alt=(
            f"Copilot result table with {len(df)} rows and columns "
            f"{', '.join(str(c) for c in table.columns)}."
        ),
    )


def _render_what_if_delta(delta: StructuredWhatIfDelta) -> None:
    """Render compact before/after Churn probability metric and Operational Risk Tier shift."""
    col_metric, col_tier = st.columns([1.3, 1.0], gap="small", vertical_alignment="center")
    with col_metric:
        st.metric(
            label=f"What-If risk ({format_prob(delta.before_prob)} -> {format_prob(delta.after_prob)})",
            value=format_prob(delta.after_prob),
            delta=format_pp_delta(delta.delta_pp),
            delta_color="inverse",
            border=False,
        )
    with col_tier:
        st.caption("Tier shift")
        before_color = RISK_BADGE_COLORS.get(delta.before_tier, "gray")
        after_color = RISK_BADGE_COLORS.get(delta.after_tier, "gray")
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.badge(f"{delta.before_tier} risk", color=before_color)
            st.badge(f"{delta.after_tier} risk", color=after_color)


def _render_assistant_message(response: ChatResponse) -> None:
    """Render a single grounded assistant turn with badges, warnings, tool trace, and visuals."""
    provider_label = PROVIDER_LABELS.get(response.provider_used, response.provider_used)
    provider_color = PROVIDER_BADGE_COLORS.get(response.provider_used, "gray")

    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.badge(provider_label, color=provider_color)
        tier = response.structured_payload.risk_tier
        if tier is not None:
            st.badge(f"{tier} risk", color=RISK_BADGE_COLORS.get(tier, "gray"))

    if response.provider_used == "unavailable":
        if response.fallback_chain_tried:
            attempts_lines = "\n".join(
                f"- `{att.provider}`: `{att.status}`"
                + (f" ({att.detail})" if att.detail else "")
                for att in response.fallback_chain_tried
            )
        else:
            attempts_lines = "- No configured cloud providers were attempted."
        st.warning(
            (
                "No cloud LLM provider could fulfill this request.\n\n"
                f"**Providers tried / skipped:**\n{attempts_lines}\n\n"
                "Set at least one of `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, or `GROQ_API_KEY` "
                "in your `.env` file and restart the dashboard to enable live analytical chat."
            ),
            title="Cloud LLM providers unavailable",
        )

    st.markdown(response.reply_markdown)

    if response.tool_calls:
        with st.status(
            f"Tools used ({len(response.tool_calls)})",
            state="complete",
            expanded=False,
            type="compact",
        ):
            for trace in response.tool_calls:
                args_str = json.dumps(trace.args, sort_keys=True)
                st.markdown(
                    f"- **`{trace.name}`** (`{trace.duration_ms} ms`) — {trace.summary}\n"
                    f"  Args: `{args_str}`"
                )

    payload = response.structured_payload
    if payload.table is not None:
        _render_structured_table(payload.table)
    if payload.what_if_delta is not None:
        _render_what_if_delta(payload.what_if_delta)
    if payload.shap_drivers is not None:
        fig, alt_text = _build_inline_shap_figure(payload.shap_drivers)
        st.plotly_chart(fig, width="stretch", alt=alt_text)


def _normalize_active_page(
    active_page: str,
) -> Literal["Executive overview", "Customer triage", "Model & drift ops"]:
    if active_page in _VALID_PAGES:
        return cast(
            Literal["Executive overview", "Customer triage", "Model & drift ops"],
            active_page,
        )
    return "Executive overview"


def _build_history_window(messages: list[dict[str, Any]], max_turns: int = 8) -> list[ChatMessage]:
    """Extract up to the last max_turns {role, content} entries for ChatRequest.history."""
    history: list[ChatMessage] = []
    for entry in messages[-max_turns:]:
        role = entry.get("role")
        if role not in ("user", "assistant"):
            continue
        content = str(entry.get("content", ""))
        history.append(ChatMessage(role=role, content=content))
    return history


def render_copilot_drawer_body(
    active_page: str,
    *,
    dispatch_fn: Callable[[ChatRequest], ChatResponse] | None = None,
) -> None:
    """Render the interactive Operations & Retention Copilot body (dialog- and AppTest-safe)."""
    st.session_state.setdefault("copilot_messages", [])
    st.session_state.setdefault("copilot_provider_override", "auto")

    messages: list[dict[str, Any]] = st.session_state["copilot_messages"]
    current_override = str(st.session_state.get("copilot_provider_override", "auto"))
    current_label = _OVERRIDE_VALUE_TO_LABEL.get(current_override, "Auto")

    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        with st.popover("Provider", icon=":material/tune:"):
            selected_label = st.radio(
                "LLM provider",
                options=list(PROVIDER_OVERRIDE_OPTIONS.keys()),
                index=list(PROVIDER_OVERRIDE_OPTIONS.keys()).index(current_label),
                key="copilot_provider_selector",
                help="Auto follows the fail-fast Gemini -> OpenRouter -> Groq failover chain.",
            )
            st.session_state["copilot_provider_override"] = PROVIDER_OVERRIDE_OPTIONS[
                str(selected_label)
            ]

        if st.button("Clear chat", icon=":material/delete_sweep:", key="copilot_clear_chat"):
            st.session_state["copilot_messages"] = []
            st.rerun()

    # Render existing conversation history
    for entry in messages:
        role = entry.get("role", "assistant")
        if role == "user":
            with st.chat_message("user"):
                st.markdown(str(entry.get("content", "")))
        else:
            with st.chat_message("assistant"):
                raw_response = entry.get("response")
                if isinstance(raw_response, dict):
                    _render_assistant_message(ChatResponse.model_validate(raw_response))
                else:
                    st.markdown(str(entry.get("content", "")))

    prompt = st.chat_input(
        "Ask about portfolio risk, customers, or drift…",
        submit_mode="disable",
        key="copilot_chat_input",
    )

    if not messages:
        suggestions_slot = st.empty()
        with suggestions_slot.container():
            st.caption(
                "Read-only assistant grounded in the 1,409-account holdout cohort and live drift telemetry."
            )
            starters = get_starter_prompts(
                active_page,
                selected_customer_id=st.session_state.get("selected_customer_id"),
            )
            selected_starter = st.pills(
                "Starter prompts",
                options=starters,
                label_visibility="collapsed",
                key=f"copilot_starters_{_page_slug(active_page)}",
            )
        if selected_starter:
            prompt = str(selected_starter)
        if prompt:
            suggestions_slot.empty()

    if prompt:
        user_text = str(prompt).strip()
        if not user_text:
            return

        history_window = _build_history_window(messages, max_turns=8)
        selected_cid = st.session_state.get("selected_customer_id")
        override_val = cast(
            ProviderOverride,
            st.session_state.get("copilot_provider_override", "auto"),
        )
        request = ChatRequest(
            message=user_text,
            history=history_window,
            context=ChatContext(
                active_page=_normalize_active_page(active_page),
                selected_customer_id=str(selected_cid) if selected_cid else None,
            ),
            provider_override=override_val,
        )

        with st.chat_message("user"):
            st.markdown(user_text)

        with st.chat_message("assistant"):
            response: ChatResponse | None = None
            with st.status(
                ":shimmer[Querying ChurnOps tools…]",
                state="running",
                type="compact",
            ) as run_status:
                try:
                    if dispatch_fn is not None:
                        response = dispatch_fn(request)
                    else:
                        api_url = get_api_base_url()
                        use_api = probe_api_connected(api_url)
                        response = dispatch_copilot_turn(
                            request,
                            use_api=use_api,
                            api_url=api_url,
                        )
                except Exception as exc:
                    logger.exception("Copilot request failed unexpectedly: %s", exc)
                    run_status.update(
                        label="Copilot request failed",
                        state="error",
                        expanded=False,
                    )
                    st.error(
                        "Unable to complete this Copilot request right now. Please try again shortly.",
                        title="Copilot request failed",
                    )
                else:
                    run_status.update(
                        label="Analysis complete",
                        state="complete",
                        expanded=False,
                    )
            if response is not None:
                _render_assistant_message(response)

        if response is not None:
            messages.append({"role": "user", "content": user_text})
            messages.append(
                {
                    "role": "assistant",
                    "content": response.reply_markdown,
                    "response": response.model_dump(),
                }
            )


@st.dialog("Operations & Retention Copilot", width="medium", position="right")
def open_copilot_drawer(active_page: str) -> None:
    """Open the right-docked Operations & Retention Copilot dialog."""
    render_copilot_drawer_body(active_page)


def render_copilot_header_controls(active_page: str) -> None:
    """Render the page-header API/Standalone badge and Copilot drawer trigger button."""
    connected = probe_api_connected(get_api_base_url())
    status_label = "API Connected" if connected else "Standalone"
    status_color = "green" if connected else "gray"
    status_help = (
        "Connected to the local FastAPI service (/predict, /explain, /chat)."
        if connected
        else "Running in-process fallback. Launch with 'uv run churn demo' to route through FastAPI."
    )
    slug = _page_slug(active_page)

    with st.container(horizontal=True, vertical_alignment="center", width="content", gap="small"):
        st.badge(status_label, color=status_color, help=status_help)
        if st.button(
            "Copilot",
            icon=":material/auto_awesome:",
            key=f"open_copilot_{slug}",
            help="Open the read-only Operations & Retention Copilot drawer.",
        ):
            open_copilot_drawer(active_page)

