# Research: Gemini + OpenRouter/Groq Tool-Calling SDKs & Streamlit 1.66.1 Primitives

> **Ticket:** [#85](https://github.com/Manwelws/Final-Project/issues/85) (Map: [#84](https://github.com/Manwelws/Final-Project/issues/84) — ChurnOps 5-Day Demo Overhaul & Operations Copilot)  
> **Environment Verified:** CPython `3.14.7`, `streamlit==1.66.1`, `httpx==0.28.1`, `pydantic==2.14.1`, `plotly==7.1.0` (repo `.venv`)

---

## Executive Summary & Recommendations

1. **LLM Tool-Calling Stack (Part A):** Add **only one new dependency** — `google-genai` (official Gemini SDK, `requires-python >= 3.11`, explicitly classifies Python `3.14`) — and use the **already-installed `httpx==0.28.1`** as a thin OpenAI-compatible HTTP client for **OpenRouter** and **Groq**, backed by a **deterministic local tool-router fallback**. Skip adding the `openai` SDK to avoid redundant transitive dependencies (`httpx2`, `jiter`, `distro`, `tqdm`).
2. **Shared Tool Schema:** Define each Copilot tool once using standard JSON Schema (`{"type": "object", "properties": ..., "required": ...}`). Feed it verbatim into `google.genai.types.FunctionDeclaration(..., parameters_json_schema=schema)` for Gemini and into `{"type": "function", "function": {"name": ..., "description": ..., "parameters": schema}}` for OpenRouter/Groq.
3. **Streamlit 1.66.1 Primitives (Part B):** All requested primitives exist natively in our installed `streamlit==1.66.1`. Two high-leverage findings directly unlock the 5-day overhaul:
   - **`st.dialog(..., position="right", width="medium")`** renders a **native, user-resizable full-height right-side drawer** — ideal for an always-accessible Operations Copilot without custom CSS drawer hacks.
   - **`alt=` is valid on both `st.plotly_chart` and `st.dataframe`** (`alt: str | None = None`), while `use_container_width` is **deprecated** (use `width="stretch"` / `width="content"`).
   - **`.streamlit/config.toml`** in 1.66.1 natively supports `[theme]`, `[theme.dark]`, `[theme.light]`, `[theme.sidebar]`, `borderColor`, `baseRadius`, `buttonRadius`, `headingFont`, `chartCategoricalColors`, `dataframeBorderColor`, `showWidgetBorder`, and 1.66's new `paddingTop` / `paddingBottom`, allowing us to eliminate most of `src/final_project/dashboard/styles.py`'s fragile CSS overrides.

---

## Part A: LLM Tool-Calling Stack in Python 3.14

### 1. Python 3.14 Compatibility & Minimal Dependency Footprint

| Package | `requires-python` / 3.14 Status | Already in `.venv`? | Verdict |
| :--- | :--- | :--- | :--- |
| **`google-genai`** | `>=3.11`; PyPI classifiers explicitly include Python 3.11–3.15 (`googleapis/python-genai` `pyproject.toml`) | No (1 new direct dep) | **Adopt** as primary Gemini client. Replaces deprecated `google-generativeai`. |
| **`httpx`** (`0.28.1`) | Installed & verified working on CPython `3.14.7` | **Yes** (`0.28.1` transitive) | **Adopt** for OpenRouter & Groq OpenAI-compatible `/chat/completions` calls (~80 lines of code, zero new deps). |
| **`pydantic`** (`2.14.1`) | Installed & verified working on CPython `3.14.7` | **Yes** (`2.14.1` transitive) | **Reuse** for tool argument validation & structured responses. |
| **`openai`** | `>=3.10` (PyPI metadata) | No | **Skip** — pulls `httpx2`, `jiter`, `anyio`, `distro`, `tqdm`, `sniffio` solely to POST one `/chat/completions` JSON payload that `httpx` already handles cleanly. |

> **Note on `google-genai` HTTP transport:** Recent `google-genai` releases default to `httpx2` as their internal transport (with legacy `httpx` opt-in via `google-genai[httpx]` + `GOOGLE_GENAI_HTTP_CLIENT=httpx`). Keeping `google-genai` isolated behind a `GeminiProvider` adapter and using `httpx` in `OpenAICompatProvider` keeps both transports cleanly decoupled.

### 2. Recommended Provider Chain & Demo-Friendly Models

Order the fallback chain from fastest/highest-quality tool-calling to zero-network guaranteed availability, **automatically skipping any provider whose API key env var is unset**:

| Priority | Provider | Env Var | Endpoint / SDK | Recommended Model(s) | Free-Tier / Demo Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1 (Primary)** | **Google Gemini** | `GEMINI_API_KEY` | `google-genai` (`genai.Client()`) | `gemini-2.5-flash` (default), `gemini-2.5-flash-lite` (fast/high-quota override) | Free tier enforces per-project RPM/TPM/RPD (~10 RPM / 250–500 RPD for Flash; ~15 RPM / ~1,000 RPD for Flash-Lite); throws `429 RESOURCE_EXHAUSTED` when exceeded. Free-tier prompts may be used by Google for product improvement; linked billing disables training. |
| **2 (Fallback 1)** | **OpenRouter** | `OPENROUTER_API_KEY` | `POST https://openrouter.ai/api/v1/chat/completions` (`httpx`) | `openrouter/free` (auto-routes to a tool-capable free model) or explicit `:free` tool-capable slug | Include `Authorization: Bearer <key>`, `Content-Type: application/json`, and optional `HTTP-Referer` + `X-OpenRouter-Title` headers. Passing `tools` with `openrouter/free` restricts routing to tool-capable free models. |
| **3 (Fallback 2)** | **Groq** | `GROQ_API_KEY` | `POST https://api.groq.com/openai/v1/chat/completions` (`httpx`) | Tool-capable Groq LPU model (e.g., `openai/gpt-oss-20b` or `openai/gpt-oss-120b` per Groq's tool-use catalog) | Ultra-low latency, but free tier has tight TPM (~8,000 TPM, ~30 RPM, ~1,000 RPD) — **keep tool JSON outputs compact** to avoid `413`/`429`. Compatibility quirks: `n` must be `1`, `messages[].name` is unsupported (`400`), `temperature=0` is normalized to `1e-8`. |
| **4 (Fallback 3)** | **Local Deterministic** | *(none required)* | Direct Python tool dispatch | Rule/keyword + parameter router calling the exact same tool functions | Guarantees 100% uptime in offline demos, CI tests, and when all keys are missing or rate-limited. Formats structured tool outputs into clean Markdown + action tables. |

### 3. Sharing Tool Schemas Across Gemini & OpenAI-Compatible Endpoints

Define every Copilot tool **once** as a canonical JSON Schema spec:

```python
from dataclasses import dataclass
from typing import Any, Callable

@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters_schema: dict[str, Any]  # Standard JSON Schema ("type": "object", ...)
    handler: Callable[..., dict[str, Any]]
```

- **Gemini (`google-genai`) adapter:** Pass `spec.parameters_schema` directly to `types.FunctionDeclaration(..., parameters_json_schema=spec.parameters_schema)` inside `types.Tool(function_declarations=[...])` (documented in `googleapis/python-genai` and `ai.google.dev` function calling docs). Use `types.GenerateContentConfig(tools=[tool], temperature=0.2, system_instruction=...)`. Inspect `response.function_calls`, execute `handler(**fc.args)`, and send back `types.Part.from_function_response(name=fc.name, response=result)`.
- **OpenRouter / Groq (`httpx`) adapter:** Map each `ToolSpec` to:
  ```python
  {
      "type": "function",
      "function": {
          "name": spec.name,
          "description": spec.description,
          "parameters": spec.parameters_schema,
      },
  }
  ```
  Send `tools=..., tool_choice="auto"`. When `message.get("tool_calls")` is present, `json.loads(tc["function"]["arguments"])`, run `handler(**args)`, and append `{"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(result)}` (omit `"name"` on tool messages for Groq compatibility!).
- **Loop guard:** Cap tool-calling iterations at `max_rounds = 3` and truncate oversized tool payloads (e.g., top-N rows) to protect Groq's ~8k TPM free-tier ceiling and keep demo latency snappy.

### 4. Timeout & Error Handling for Clean Fallback

- **`google-genai`:**
  - Configure timeout via `types.HttpOptions(timeout=15_000)` — **critical detail: `HttpOptions.timeout` is in milliseconds**, not seconds (`15_000` = 15s).
  - Catch `google.genai.errors.APIError` (covers both `ClientError` 4xx such as `401`, `403`, `429` and `ServerError` 5xx such as `500`, `503`, `504`) plus transport timeout/connection exceptions, log the failure reason, and immediately advance to the next provider.
- **`httpx` (OpenRouter / Groq):**
  - Use explicit `httpx.Timeout(connect=5.0, read=15.0, write=5.0, pool=5.0)`.
  - Catch `httpx.TimeoutException`, `httpx.HTTPStatusError` (`401`, `403`, `408`, `413`, `429`, `5xx`), `httpx.RequestError`, and `json.JSONDecodeError` (malformed tool-call arguments).
- **Observability in UI:** Return a `CopilotResponse(answer_md, provider_used, model_used, tool_calls, fallback_reason)` dataclass so the Streamlit UI can display an honest `st.badge` (e.g., `Gemini 2.5 Flash`, `OpenRouter`, `Groq`, or `Local Deterministic`) and an expandable `st.status` showing which tools ran.

---

## Part B: Streamlit 1.66.1 Native Primitives (Verified in `.venv`)

All signatures below were verified directly against the installed `streamlit==1.66.1` package on CPython `3.14.7`.

### 1. Chat, Overlay, & Interactivity Primitives

| Primitive | Verified 1.66.1 Signature Highlights | Recommended Use in ChurnOps Overhaul |
| :--- | :--- | :--- |
| **`st.chat_message`** | `(name, *, avatar=None, width='stretch') -> DeltaGenerator` | Render user & copilot turns with native avatars and rich Markdown/charts/tables inside bubbles. |
| **`st.chat_input`** | `(placeholder='Your message', *, key=None, max_chars=None, disabled=False, submit_mode='submit'\|'disable'\|'stop', on_submit=None, width='stretch', height='content')` | Use `submit_mode="stop"` or `"disable"` during LLM/tool execution so users cannot double-submit and can cancel slow calls cleanly. |
| **`st.dialog`** | `(title, *, width='small'\|'medium'\|'large', position='center'\|'left'\|'right', dismissible=True, icon=None, on_dismiss='ignore'\|'rerun')` | **`position="right", width="medium"`** creates a **native user-resizable full-height right drawer** (up to 750px wide) — ideal for launching the Copilot from any page without custom CSS. |
| **`st.popover`** | `(label, *, type='secondary', icon=None, width='content', key=None, on_change='ignore'\|'rerun')` | Quick provider/model switcher, filter controls, or "Explain this metric" contextual help without cluttering the page. |
| **`st.segmented_control`** | `(label, options, *, selection_mode='single'\|'multi', default=None, required=False, on_change='rerun'\|'ignore', bind=None, persist_state=None)` | Replace radio buttons / bulky selectboxes for mode toggles (e.g., Static vs Adaptive strategy, risk tier tabs, provider mode). Supports `on_change="ignore"` in 1.66. |
| **`st.pills`** | `(label, options, *, selection_mode='single'\|'multi', default=None, required=False, on_change='rerun'\|'ignore', bind=None, persist_state=None)` | Suggested Copilot starter prompts ("Why did AUC drop in Week 5?", "Top 5 at-risk accounts", "Simulate +10% discount") and compact segment filters. |
| **`st.navigation` & `st.Page`** | `st.navigation(pages, *, position='sidebar'\|'hidden'\|'top', expanded=False)` | Already used in `app.py`; supports `position="top"` for a cleaner executive top-nav bar or grouped sections (`dict[str, list[Page]]`). |
| **`st.fragment`** | `(func=None, *, run_every=None, parallel=False, key=None)` | Isolate interactive Copilot chat, retention triage sliders, and SHAP what-if controls so interactions rerun only the fragment instead of the entire dashboard. |
| **`st.status`** | `(label, *, expanded=False, state='running'\|'complete'\|'error', width='stretch')` | Live tool-call execution trace inside `st.chat_message("assistant")` (e.g., "Calling `get_drift_summary()` → Done"). |
| **`st.write_stream`** | `(stream, *, cursor=None)` | Smooth token/chunk rendering for Copilot responses (even when simulating streaming on non-streamed tool-call final answers). |
| **`st.metric`** | `(label, value, delta=None, delta_color='normal', *, help=None, icon=None, border=False, width='stretch', chart_data=None, chart_type='line'\|'bar'\|'area', delta_arrow='auto', format=None, delta_description=None)` | **`border=True` + `chart_data` sparklines + `icon` + `delta_description`** completely replaces the fragile `.glass-card` / `.metric-container` HTML cards in `styles.py`! |
| **`st.container`** | `(*, border=None, key=None, width='stretch', height='content', horizontal=False, wrap=True, horizontal_alignment='left', vertical_alignment='top', gap='small', autoscroll=None)` | Native bordered cards (`border=True`), horizontal flex rows (`horizontal=True, gap="small"`), and scrollable chat history containers (`height=480, autoscroll=True`). |
| **`st.badge` & `st.space`** | `st.badge(label, *, icon=None, color='blue'\|'green'\|'orange'\|'red'\|'violet'\|'gray'\|'primary')`; `st.space(size='small')` | Replaces custom `.badge-*` HTML spans and `<div style='height: 0.8rem;'>` spacers in `app.py`. |

### 2. Accessibility (`alt=`) & Sizing Deprecations (`use_container_width`)

- **`alt=` on `st.plotly_chart` and `st.dataframe` is VALID in Streamlit 1.66.1:**
  - `st.plotly_chart(..., alt: str | None = None)`: Sets an accessible description for screen readers and assistive technologies.
  - `st.dataframe(..., alt: str | None = None)`: Sets a short, plain-text accessible name for the data grid.
  - **Gotcha:** Passing an empty or whitespace-only string (`alt=""`) is treated as `None` and **logs a warning** on `st.plotly_chart` — always pass a concise, meaningful description or omit `alt`.
- **`use_container_width` is DEPRECATED in 1.66.1** on both `st.plotly_chart` and `st.dataframe`. Always use `width="stretch"` (now the default) or `width="content"`.

### 3. Native `.streamlit/config.toml` Theming (Replacing `styles.py` CSS Hacks)

`streamlit==1.66.1` exposes rich native theming keys under `[theme]`, `[theme.dark]`, `[theme.light]`, and `[theme.sidebar]` (verified via `streamlit.config.get_config_options()`):

- **Layout & Spacing (New in 1.66):** `paddingTop`, `paddingBottom` (also per-sidebar).
- **Colors & Surfaces:** `primaryColor`, `backgroundColor`, `secondaryBackgroundColor`, `textColor`, `borderColor`, `linkColor`, `codeBackgroundColor`, `codeTextColor`, plus semantic palette tokens (`blueColor`, `greenColor`, `orangeColor`, `redColor`, `violetColor`, `grayColor` and their `*BackgroundColor` / `*TextColor` variants).
- **Shapes & Borders:** `baseRadius`, `buttonRadius`, `showWidgetBorder`.
- **Typography:** `font`, `headingFont`, `headingFontSizes`, `headingFontWeights`, `baseFontSize`, `baseFontWeight`, `codeFont`, `codeFontSize`.
- **Charts & Dataframes:** `chartCategoricalColors`, `chartSequentialColors`, `chartDivergingColors`, `dataframeBorderColor`, `dataframeHeaderBackgroundColor`, `dataframeHeaderTextColor`.

#### Concrete Migration Map for Current Repo Hacks (`src/final_project/dashboard/`)

| Current Fragile HTML/CSS Hack | Native Streamlit 1.66.1 Replacement |
| :--- | :--- |
| `[data-testid="stSidebar"]` & `.stSelectbox` / `.stTextInput` `!important` CSS in `styles.py` | `.streamlit/config.toml` `[theme]`, `[theme.sidebar]`, `borderColor`, `baseRadius`, `showWidgetBorder = true` |
| `.glass-card`, `.metric-container`, `.metric-value`, `.metric-delta` raw HTML | `st.metric(..., border=True, icon=..., chart_data=..., delta_description=...)` & `st.container(border=True)` |
| `<span class="badge badge-emerald">...</span>` in `app.py` | `st.badge("API Service Online (8000)", icon=":material/check_circle:", color="green")` |
| `<div style='height: 0.8rem;'></div>` & `<hr style='...'>` in `app.py` | `st.space("small")` and `st.divider()` |
| Custom flex header divs in `app.py` | `st.container(horizontal=True, vertical_alignment="center", gap="small")` |

---

## Primary Sources

1. **Google GenAI Python SDK (`google-genai`)**: Official repository & `pyproject.toml` (`requires-python = ">=3.11"`, Python 3.14 classifier, `FunctionDeclaration.parameters_json_schema`, `HttpOptions(timeout=...)`, `google.genai.errors.APIError` / `ClientError` / `ServerError`) — https://github.com/googleapis/python-genai & https://ai.google.dev/gemini-api/docs/function-calling
2. **Gemini API Models & Rate Limits**: Free-tier RPM/TPM/RPD limits, `429 RESOURCE_EXHAUSTED`, and data-usage terms — https://ai.google.dev/gemini-api/docs/rate-limits & https://ai.google.dev/gemini-api/docs/models
3. **OpenRouter API Docs**: OpenAI-compatible `/api/v1/chat/completions`, `openrouter/free` router, tool calling (`tools`, `tool_choice`), and `HTTP-Referer` / `X-OpenRouter-Title` headers — https://openrouter.ai/docs/features/tool-calling & https://openrouter.ai/models?supported_parameters=tools
4. **Groq API Docs**: OpenAI-compatible `https://api.groq.com/openai/v1`, tool use models, compatibility differences (`messages[].name`, `n=1`, `temperature=0`), and rate limits — https://console.groq.com/docs/openai & https://console.groq.com/docs/tool-use
5. **PyPI Package Metadata (`google-genai`, `openai`)**: Dependency lists (`httpx2`, `pydantic`, `google-auth`, optional `google-genai[httpx]`) — https://pypi.org/project/google-genai/ & https://pypi.org/project/openai/
6. **Streamlit 1.66.1 Installed Package Introspection & Official Docs**: Direct runtime inspection of `streamlit==1.66.1` in `.venv` (`inspect.signature`, `streamlit.config.get_config_options()`, and element docstrings) plus Streamlit release notes & theming reference — https://docs.streamlit.io/develop/concepts/configuration/theming & https://docs.streamlit.io/develop/quick-reference/release-notes
