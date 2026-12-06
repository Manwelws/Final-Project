"""Operations & Retention Copilot core package."""

from __future__ import annotations

from final_project.copilot.providers import (
    GeminiProvider,
    GroqProvider,
    LLMProvider,
    LLMToolCall,
    OpenRouterProvider,
    ProviderTimeoutError,
    ProviderTurnResult,
    ProviderUnavailableError,
)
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
from final_project.copilot.service import (
    SYSTEM_PROMPT,
    CopilotService,
    create_default_copilot_service,
)
from final_project.copilot.tools import (
    TOOL_DEFINITIONS,
    CopilotToolbox,
    ToolDefinition,
    extract_structured_payload,
    to_gemini_function_declarations,
    to_openai_tools,
)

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
