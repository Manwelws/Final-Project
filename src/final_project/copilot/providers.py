"""Injectable LLM providers (Gemini, OpenRouter, Groq) with fail-fast zero-retry semantics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import json
import logging
import os
from typing import Any, Protocol, runtime_checkable

from google import genai
from google.genai import types
import httpx

from final_project.copilot.tools import (
    to_gemini_function_declarations,
    to_openai_tools,
)

logger = logging.getLogger(__name__)


class ProviderTimeoutError(Exception):
    """Raised when an LLM provider call exceeds the configured timeout budget."""


class ProviderUnavailableError(Exception):
    """Raised when an LLM provider returns an error (429, 5xx, 4xx, or malformed payload)."""


@dataclass(frozen=True)
class LLMToolCall:
    """Normalized tool call request returned by an LLM provider."""

    id: str
    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProviderTurnResult:
    """Normalized single-turn response from an LLM provider."""

    text: str | None = None
    tool_calls: list[LLMToolCall] = field(default_factory=list)


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol implemented by all injectable copilot LLM providers."""

    name: str

    def is_configured(self) -> bool:
        """Return True if the provider has the required API key configured."""
        ...

    def complete_turn(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        timeout_seconds: float,
    ) -> ProviderTurnResult:
        """Execute a single LLM turn with tool schemas and zero retries."""
        ...


def _convert_messages_to_gemini_contents(messages: list[dict[str, Any]]) -> list[types.Content]:
    """Convert canonical conversation messages to google-genai Content objects."""
    contents: list[types.Content] = []
    idx = 0
    total = len(messages)
    while idx < total:
        msg = messages[idx]
        role = msg.get("role")
        if role == "user":
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=str(msg.get("content", "")))],
                )
            )
            idx += 1
        elif role == "assistant":
            parts: list[types.Part] = []
            text = msg.get("content")
            if text:
                parts.append(types.Part.from_text(text=str(text)))
            for tc in msg.get("tool_calls") or []:
                parts.append(
                    types.Part.from_function_call(
                        name=str(tc["name"]),
                        args=dict(tc.get("args") or {}),
                    )
                )
            if not parts:
                parts.append(types.Part.from_text(text=""))
            contents.append(types.Content(role="model", parts=parts))
            idx += 1
        elif role == "tool":
            # Group consecutive tool responses into one user Content turn for Gemini.
            tool_parts: list[types.Part] = []
            while idx < total and messages[idx].get("role") == "tool":
                tmsg = messages[idx]
                raw_content = tmsg.get("content")
                response_dict = (
                    raw_content if isinstance(raw_content, dict) else {"result": raw_content}
                )
                tool_parts.append(
                    types.Part.from_function_response(
                        name=str(tmsg.get("tool_name", "")),
                        response=response_dict,
                    )
                )
                idx += 1
            contents.append(types.Content(role="user", parts=tool_parts))
        else:
            idx += 1
    return contents


class GeminiProvider:
    """Google Gemini provider via google-genai SDK with millisecond timeout and 0 retries."""

    name: str = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
        self._model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        self._client_factory = client_factory or genai.Client

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def complete_turn(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        timeout_seconds: float,
    ) -> ProviderTurnResult:
        if not self.is_configured():
            raise ProviderUnavailableError("GEMINI_API_KEY is not configured")

        timeout_ms = max(1, int(timeout_seconds * 1000))
        http_options = types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        contents = _convert_messages_to_gemini_contents(messages)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[types.Tool(function_declarations=to_gemini_function_declarations())],
            temperature=0.2,
        )

        try:
            client = self._client_factory(api_key=self._api_key, http_options=http_options)
            response = client.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )
        except (TimeoutError, httpx.TimeoutException) as exc:
            logger.warning("Gemini request timed out after %.1fs: %s", timeout_seconds, exc)
            raise ProviderTimeoutError(f"Gemini Timeout ({timeout_seconds:.1f}s)") from exc
        except Exception as exc:
            msg = str(exc).lower()
            logger.warning("Gemini request failed (%s): %s", type(exc).__name__, exc)
            if "timeout" in msg or "deadline" in msg or "504" in msg:
                raise ProviderTimeoutError(f"Gemini Timeout ({type(exc).__name__})") from exc
            raise ProviderUnavailableError(f"Gemini {type(exc).__name__}") from exc

        tool_calls: list[LLMToolCall] = []
        text_chunks: list[str] = []

        candidates = getattr(response, "candidates", None) or []
        if candidates:
            content = getattr(candidates[0], "content", None)
            parts = getattr(content, "parts", None) or []
            for idx, part in enumerate(parts):
                fc = getattr(part, "function_call", None)
                if fc is not None and getattr(fc, "name", None):
                    raw_args = getattr(fc, "args", None)
                    args_dict = dict(raw_args) if isinstance(raw_args, dict) else {}
                    call_id = getattr(fc, "id", None) or f"gemini_call_{idx}"
                    tool_calls.append(
                        LLMToolCall(id=str(call_id), name=str(fc.name), args=args_dict)
                    )
                part_text = getattr(part, "text", None)
                if part_text:
                    text_chunks.append(str(part_text))

        if not tool_calls and not text_chunks:
            fallback_text = getattr(response, "text", None)
            if fallback_text:
                text_chunks.append(str(fallback_text))

        return ProviderTurnResult(
            text="\n".join(text_chunks).strip() if text_chunks else None,
            tool_calls=tool_calls,
        )


def _format_openai_messages(
    system_prompt: str,
    messages: list[dict[str, Any]],
    *,
    compact_tool_json: bool = False,
) -> list[dict[str, Any]]:
    """Format canonical messages for OpenAI-compatible chat completions without messages[].name."""
    formatted: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for msg in messages:
        role = msg.get("role")
        if role == "user":
            formatted.append({"role": "user", "content": str(msg.get("content", ""))})
        elif role == "assistant":
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": msg.get("content"),
            }
            tcs = msg.get("tool_calls") or []
            if tcs:
                entry["tool_calls"] = [
                    {
                        "id": str(tc["id"]),
                        "type": "function",
                        "function": {
                            "name": str(tc["name"]),
                            "arguments": json.dumps(
                                tc.get("args") or {},
                                separators=(",", ":") if compact_tool_json else None,
                            ),
                        },
                    }
                    for tc in tcs
                ]
            formatted.append(entry)
        elif role == "tool":
            raw_content = msg.get("content")
            if isinstance(raw_content, str):
                serialized = raw_content
            elif compact_tool_json:
                serialized = json.dumps(raw_content, separators=(",", ":"))
            else:
                serialized = json.dumps(raw_content)
            # Explicitly omit "name" on tool messages (Groq returns HTTP 400 if present).
            formatted.append(
                {
                    "role": "tool",
                    "tool_call_id": str(msg.get("tool_call_id", "")),
                    "content": serialized,
                }
            )
    return formatted


def _parse_openai_response(data: dict[str, Any]) -> ProviderTurnResult:
    """Parse an OpenAI-compatible chat/completions JSON response into ProviderTurnResult."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderUnavailableError("Provider returned empty choices list")

    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ProviderUnavailableError("Provider response missing choices[0].message")

    raw_text = message.get("content")
    text = str(raw_text).strip() if isinstance(raw_text, str) and raw_text.strip() else None

    tool_calls: list[LLMToolCall] = []
    for idx, tc in enumerate(message.get("tool_calls") or []):
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
                args_dict = parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                args_dict = {}
        elif isinstance(raw_args, dict):
            args_dict = dict(raw_args)
        else:
            args_dict = {}

        call_id = str(tc.get("id") or f"call_{idx}")
        tool_calls.append(LLMToolCall(id=call_id, name=str(fn["name"]), args=args_dict))

    return ProviderTurnResult(text=text, tool_calls=tool_calls)


class _OpenAICompatibleProvider:
    """Base HTTPX client for OpenAI-compatible chat/completions providers with 0 retries."""

    name: str
    endpoint_url: str
    compact_tool_json: bool = False

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        extra_headers: dict[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._extra_headers = dict(extra_headers or {})
        self._transport = transport

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def complete_turn(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        timeout_seconds: float,
    ) -> ProviderTurnResult:
        if not self.is_configured():
            raise ProviderUnavailableError(f"{self.name} API key is not configured")

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            **self._extra_headers,
        }
        payload = {
            "model": self._model,
            "messages": _format_openai_messages(
                system_prompt,
                messages,
                compact_tool_json=self.compact_tool_json,
            ),
            "tools": to_openai_tools(),
            "tool_choice": "auto",
            "temperature": 0.2,
        }

        try:
            with httpx.Client(timeout=timeout_seconds, transport=self._transport) as client:
                response = client.post(self.endpoint_url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            logger.warning("%s timed out after %.1fs: %s", self.name, timeout_seconds, exc)
            raise ProviderTimeoutError(f"{self.name} Timeout ({timeout_seconds:.1f}s)") from exc
        except httpx.HTTPError as exc:
            logger.warning("%s HTTP error (%s): %s", self.name, type(exc).__name__, exc)
            raise ProviderUnavailableError(f"{self.name} {type(exc).__name__}") from exc

        if response.status_code >= 400:
            logger.warning(
                "%s returned HTTP %s: %s",
                self.name,
                response.status_code,
                response.text[:200],
            )
            raise ProviderUnavailableError(f"{self.name} HTTP {response.status_code}")

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderUnavailableError(f"{self.name} returned non-JSON body") from exc

        if not isinstance(data, dict):
            raise ProviderUnavailableError(f"{self.name} returned unexpected JSON payload")
        return _parse_openai_response(data)


class OpenRouterProvider(_OpenAICompatibleProvider):
    """OpenRouter chat/completions provider via httpx with required attribution headers and 0 retries."""

    name: str = "openrouter"
    endpoint_url: str = "https://openrouter.ai/api/v1/chat/completions"
    compact_tool_json: bool = False

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        referer: str = "https://github.com/churnops-copilot",
        title: str = "ChurnOps Retention Copilot",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "").strip()
        resolved_model = model or os.getenv("OPENROUTER_MODEL", "openrouter/free").strip() or "openrouter/free"
        super().__init__(
            api_key=resolved_key,
            model=resolved_model,
            extra_headers={
                "HTTP-Referer": referer,
                "X-OpenRouter-Title": title,
            },
            transport=transport,
        )


class GroqProvider(_OpenAICompatibleProvider):
    """Groq chat/completions provider via httpx with compact JSON tool payloads and no messages[].name."""

    name: str = "groq"
    endpoint_url: str = "https://api.groq.com/openai/v1/chat/completions"
    compact_tool_json: bool = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY", "").strip()
        resolved_model = (
            model
            or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
            or "llama-3.3-70b-versatile"
        )
        super().__init__(
            api_key=resolved_key,
            model=resolved_model,
            transport=transport,
        )
