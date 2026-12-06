"""Pydantic request, response, and structured payload schemas for the Operations & Retention Copilot."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ProviderOverride = Literal["auto", "gemini", "openrouter", "groq"]
ProviderUsed = Literal["gemini", "openrouter", "groq", "unavailable"]


class ChatMessage(BaseModel):
    """Single conversation turn between the analyst and the copilot."""

    role: Literal["user", "assistant"]
    content: str


class ChatContext(BaseModel):
    """Active dashboard page and optional selected customer context."""

    active_page: Literal[
        "Executive overview",
        "Customer triage",
        "Model & drift ops",
    ] = "Executive overview"
    selected_customer_id: str | None = None


class ProviderAttempt(BaseModel):
    """Trace record of a single LLM provider call attempt in the failover chain."""

    provider: str
    status: Literal["ok", "skipped_missing_key", "timeout", "error"]
    detail: str | None = None


class ToolCallTrace(BaseModel):
    """Audit trace for a single read-only tool invocation during a chat turn."""

    name: str
    args: dict[str, Any]
    summary: str
    duration_ms: int


class StructuredTable(BaseModel):
    """Compact tabular payload for rendering customer lists or comparisons."""

    columns: list[str]
    rows: list[list[Any]]


class StructuredShapDrivers(BaseModel):
    """Parent-grouped SHAP risk drivers and protective factors for a customer."""

    risk_drivers: list[dict[str, Any]]
    protective_factors: list[dict[str, Any]]


class StructuredWhatIfDelta(BaseModel):
    """Before/after churn probability and Operational Risk Tier delta from What-If simulation."""

    before_prob: float
    after_prob: float
    delta_pp: float
    before_tier: str
    after_tier: str


class StructuredPayload(BaseModel):
    """Optional structured UI artifacts extracted from executed read-only tools."""

    risk_tier: Literal["Low", "Medium", "High"] | None = None
    table: StructuredTable | None = None
    shap_drivers: StructuredShapDrivers | None = None
    what_if_delta: StructuredWhatIfDelta | None = None


class ChatRequest(BaseModel):
    """Inbound copilot chat request."""

    message: str = Field(..., min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)
    context: ChatContext = Field(default_factory=ChatContext)
    provider_override: ProviderOverride = "auto"

    @field_validator("message")
    @classmethod
    def _validate_non_whitespace_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message must not be empty or whitespace-only")
        return value


class ChatResponse(BaseModel):
    """Outbound copilot chat response with provider failover and tool traces."""

    reply_markdown: str
    provider_used: ProviderUsed
    fallback_chain_tried: list[ProviderAttempt]
    tool_calls: list[ToolCallTrace]
    structured_payload: StructuredPayload = Field(default_factory=StructuredPayload)
