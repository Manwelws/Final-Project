"""Operations & Retention Copilot core package."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from final_project.copilot.schemas import (
    ChatContext,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ProviderAttempt,
    ProviderOverride,
    ProviderUsed,
    StructuredPayload,
    StructuredShapDrivers,
    StructuredTable,
    StructuredWhatIfDelta,
    ToolCallTrace,
)

_LAZY_EXPORTS: dict[str, str] = {
    "GeminiProvider": "final_project.copilot.providers",
    "GroqProvider": "final_project.copilot.providers",
    "LLMProvider": "final_project.copilot.providers",
    "LLMToolCall": "final_project.copilot.providers",
    "OpenRouterProvider": "final_project.copilot.providers",
    "ProviderTimeoutError": "final_project.copilot.providers",
    "ProviderTurnResult": "final_project.copilot.providers",
    "ProviderUnavailableError": "final_project.copilot.providers",
    "SYSTEM_PROMPT": "final_project.copilot.service",
    "CopilotService": "final_project.copilot.service",
    "create_default_copilot_service": "final_project.copilot.service",
    "TOOL_DEFINITIONS": "final_project.copilot.tools",
    "CopilotToolbox": "final_project.copilot.tools",
    "ToolDefinition": "final_project.copilot.tools",
    "extract_structured_payload": "final_project.copilot.tools",
    "to_gemini_function_declarations": "final_project.copilot.tools",
    "to_openai_tools": "final_project.copilot.tools",
}

__all__ = [
    "ChatContext",
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "CopilotService",
    "CopilotToolbox",
    "GeminiProvider",
    "GroqProvider",
    "LLMProvider",
    "LLMToolCall",
    "OpenRouterProvider",
    "ProviderAttempt",
    "ProviderOverride",
    "ProviderTimeoutError",
    "ProviderTurnResult",
    "ProviderUnavailableError",
    "ProviderUsed",
    "SYSTEM_PROMPT",
    "StructuredPayload",
    "StructuredShapDrivers",
    "StructuredTable",
    "StructuredWhatIfDelta",
    "TOOL_DEFINITIONS",
    "ToolCallTrace",
    "ToolDefinition",
    "create_default_copilot_service",
    "extract_structured_payload",
    "to_gemini_function_declarations",
    "to_openai_tools",
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value
