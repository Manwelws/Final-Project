"""Operations & Retention Copilot orchestration service with fail-fast LLM failover."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import time
from typing import Any, Literal, cast

import pandas as pd

from final_project.analytics import (
    build_scored_holdout_cohort,
    compute_feature_psi_matrix,
    split_model_holdout,
)
from final_project.copilot.providers import (
    GeminiProvider,
    GroqProvider,
    LLMProvider,
    OpenRouterProvider,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from final_project.copilot.schemas import (
    ChatRequest,
    ChatResponse,
    ProviderAttempt,
    ProviderUsed,
    StructuredPayload,
    ToolCallTrace,
)
from final_project.copilot.tools import (
    CopilotToolbox,
    extract_structured_payload,
)
from final_project.data import load_features_and_target
from final_project.explainability import get_or_create_explainer
from final_project.registry import ModelBundle

SYSTEM_PROMPT = """You are the Operations & Retention Copilot for the ChurnOps production churn prediction system.

Strict Operating Rules:
1. ZERO FABRICATION: Never invent customer IDs, churn probabilities, SHAP attributions, dollar amounts, PSI values, or Live AUC metrics. Always invoke the provided read-only tools and ground every figure in their outputs. If a customer is not found or drift data is unavailable, state that clearly.
2. STRICTLY READ-ONLY: You cannot mutate any state. If asked to retrain a model, edit customer records, update a CRM, send emails/offers, or change the Cost-Optimal Cutoff or artifacts, politely refuse, explain that you are strictly read-only, and offer a read-only analysis or a Counterfactual What-If Simulation instead.
3. CANONICAL DOMAIN VOCABULARY: Use exact system terminology — Churn, Churner, Covariate Drift, Concept Drift, Population Stability Index (PSI), Label Lag (2 weeks), Live AUC (prequential test-then-train), Performance Decay Trigger, Cost-Optimal Cutoff, Operational Risk Tier (Low, Medium, High), Counterfactual What-If Simulation, and Reference Data. Never use banned synonyms (avoid: attrition, turnover, cancellation, lost customer, defector, feature drift, data drift, model decay, label delay, feedback delay, in-sample AUC, risk bucket, severity level, customer chatbot, support bot, autonomous agent, SMOTE).
4. CONCISE EXECUTIVE STYLE: Lead with the direct grounded answer, cite exact customer IDs and metrics, and summarize recommended retention playbooks clearly in Markdown."""


def _build_unavailable_message(attempts: list[ProviderAttempt]) -> str:
    """Build an honest, non-fabricated response when no LLM provider could fulfill the turn."""
    env_hint = (
        "Configure at least one provider API key (`GEMINI_API_KEY`, `OPENROUTER_API_KEY`, "
        "or `GROQ_API_KEY`) to enable live analytical chat."
    )
    if not attempts:
        return (
            "The Operations & Retention Copilot is currently unavailable because no LLM providers "
            f"were attempted. {env_hint}"
        )
    summary = "; ".join(f"{a.provider}: {a.status}" for a in attempts)
    all_missing = all(a.status == "skipped_missing_key" for a in attempts)
    if all_missing:
        return (
            "The Operations & Retention Copilot is currently unavailable because no LLM provider "
            f"API keys are configured ({summary}). {env_hint}"
        )
    return (
        "The Operations & Retention Copilot is temporarily unavailable because all attempted LLM "
        f"providers failed ({summary}). {env_hint} Please try again shortly."
    )


class CopilotService:
    """Orchestrates grounded read-only tool calling and fail-fast provider failover."""

    def __init__(
        self,
        toolbox: CopilotToolbox,
        providers: Sequence[LLMProvider] | None = None,
        timeout_seconds: float = 12.0,
        max_tool_rounds: int = 4,
        max_history_turns: int = 8,
    ) -> None:
        self._toolbox = toolbox
        self._providers: list[LLMProvider] = (
            list(providers)
            if providers is not None
            else [GeminiProvider(), OpenRouterProvider(), GroqProvider()]
        )
        self._timeout_seconds = float(timeout_seconds)
        self._max_tool_rounds = max(1, int(max_tool_rounds))
        self._max_history_turns = max(0, int(max_history_turns))

    def _select_providers(self, provider_override: str) -> list[LLMProvider]:
        if provider_override == "auto":
            return list(self._providers)
        return [p for p in self._providers if p.name == provider_override]

    def _build_initial_messages(self, request: ChatRequest) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if self._max_history_turns > 0 and request.history:
            for turn in request.history[-self._max_history_turns :]:
                messages.append({"role": turn.role, "content": turn.content})

        selected_cid = request.context.selected_customer_id or "none"
        user_content = (
            f"[Context: active_page={request.context.active_page}; "
            f"selected_customer_id={selected_cid}]\n"
            f"{request.message.strip()}"
        )
        messages.append({"role": "user", "content": user_content})
        return messages

    def chat(self, request: ChatRequest) -> ChatResponse:
        """Process a chat turn with fail-fast provider failover and bounded tool execution."""
        candidates = self._select_providers(request.provider_override)
        base_messages = self._build_initial_messages(request)
        attempts: list[ProviderAttempt] = []

        for provider in candidates:
            if not provider.is_configured():
                attempts.append(
                    ProviderAttempt(
                        provider=provider.name,
                        status="skipped_missing_key",
                        detail="API key not configured",
                    )
                )
                continue

            messages = [dict(m) for m in base_messages]
            tool_traces: list[ToolCallTrace] = []
            executed_tools: list[tuple[str, dict[str, Any]]] = []

            try:
                for round_idx in range(self._max_tool_rounds + 1):
                    turn = provider.complete_turn(
                        SYSTEM_PROMPT,
                        messages,
                        self._timeout_seconds,
                    )
                    if not turn.tool_calls:
                        attempts.append(ProviderAttempt(provider=provider.name, status="ok"))
                        reply = turn.text or "I completed the analysis but received no text response."
                        return ChatResponse(
                            reply_markdown=reply,
                            provider_used=cast(ProviderUsed, provider.name),
                            fallback_chain_tried=attempts,
                            tool_calls=tool_traces,
                            structured_payload=extract_structured_payload(executed_tools),
                        )

                    if round_idx >= self._max_tool_rounds:
                        attempts.append(
                            ProviderAttempt(
                                provider=provider.name,
                                status="ok",
                                detail=f"Stopped after max_tool_rounds={self._max_tool_rounds}",
                            )
                        )
                        summary_lines = [f"- {t.name}: {t.summary}" for t in tool_traces]
                        reply = turn.text or (
                            "Reached the maximum tool-call budget for this turn. "
                            "Grounded tool results gathered:\n" + "\n".join(summary_lines)
                        )
                        return ChatResponse(
                            reply_markdown=reply,
                            provider_used=cast(ProviderUsed, provider.name),
                            fallback_chain_tried=attempts,
                            tool_calls=tool_traces,
                            structured_payload=extract_structured_payload(executed_tools),
                        )

                    messages.append(
                        {
                            "role": "assistant",
                            "content": turn.text,
                            "tool_calls": [
                                {"id": tc.id, "name": tc.name, "args": dict(tc.args)}
                                for tc in turn.tool_calls
                            ],
                        }
                    )
                    for tc in turn.tool_calls:
                        t0 = time.perf_counter()
                        result, summary = self._toolbox.execute_tool(tc.name, tc.args)
                        duration_ms = int(round((time.perf_counter() - t0) * 1000))
                        tool_traces.append(
                            ToolCallTrace(
                                name=tc.name,
                                args=dict(tc.args),
                                summary=summary,
                                duration_ms=duration_ms,
                            )
                        )
                        executed_tools.append((tc.name, result))
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "tool_name": tc.name,
                                "content": result,
                            }
                        )
            except ProviderTimeoutError as exc:
                attempts.append(
                    ProviderAttempt(
                        provider=provider.name,
                        status="timeout",
                        detail=str(exc),
                    )
                )
                continue
            except ProviderUnavailableError as exc:
                attempts.append(
                    ProviderAttempt(
                        provider=provider.name,
                        status="error",
                        detail=str(exc),
                    )
                )
                continue

        unavailable_status: Literal["unavailable"] = "unavailable"
        return ChatResponse(
            reply_markdown=_build_unavailable_message(attempts),
            provider_used=unavailable_status,
            fallback_chain_tried=attempts,
            tool_calls=[],
            structured_payload=StructuredPayload(),
        )


def create_default_copilot_service(
    *,
    bundle: ModelBundle | None = None,
    explainer: Any | None = None,
    data_dir: Path | str = "data/processed",
    model_dir: Path | str = "models",
    raw_excel_path: Path | str = "data/raw/Telco_customer_churn.xlsx",
    drift_path: Path | str = "data/drift/drift_metrics.csv",
    reference_path: Path | str = "data/reference/X_reference.csv",
    live_features_dir: Path | str = "data/live/features",
    providers: Sequence[LLMProvider] | None = None,
    timeout_seconds: float = 12.0,
) -> CopilotService:
    """Load production model, scored holdout cohort, and drift artifacts without Streamlit."""
    X, y = load_features_and_target(Path(data_dir))
    resolved_bundle = bundle if bundle is not None else ModelBundle.load(Path(model_dir))
    _, X_test, _, y_test = split_model_holdout(
        X,
        y,
        test_samples=resolved_bundle.metadata.test_samples,
        random_state=resolved_bundle.metadata.random_state,
    )
    cohort_df = build_scored_holdout_cohort(
        bundle=resolved_bundle,
        X_test=X_test,
        y_test=y_test,
        raw_excel_path=raw_excel_path,
    )
    resolved_explainer = (
        explainer if explainer is not None else get_or_create_explainer(resolved_bundle.model)
    )

    drift_file = Path(drift_path)
    drift_df = pd.read_csv(drift_file) if drift_file.exists() else None
    psi_df = compute_feature_psi_matrix(Path(reference_path), Path(live_features_dir))
    feature_psi_df = psi_df if not psi_df.empty else None

    toolbox = CopilotToolbox(
        bundle=resolved_bundle,
        cohort_df=cohort_df,
        X_test=X_test,
        y_test=y_test,
        explainer=resolved_explainer,
        drift_df=drift_df,
        feature_psi_df=feature_psi_df,
    )
    return CopilotService(
        toolbox=toolbox,
        providers=providers,
        timeout_seconds=timeout_seconds,
    )
