"""LLM access with automatic fallback: Gemini (primary) -> Groq (secondary).

Two entry points used by the graph nodes:
  call_structured(schema, ...) -> validated Pydantic object (structured output)
  call_with_tools(tools, ...)  -> AIMessage whose tool_calls the graph executes

Fallback triggers: rate limits / timeouts (after the SDK's own bounded retries),
service errors, auth/config errors, internal budget exhausted, or output that is
still malformed after one corrective retry."""
import time
from functools import lru_cache

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from scout import config, storage


class LLMUnavailable(Exception):
    """Every configured LLM provider failed."""


# provider -> time it was disabled. Auth/config errors are not retried for DISABLE_SECONDS.
_disabled: dict[str, float] = {}
DISABLE_SECONDS = 600


@lru_cache(maxsize=4)
def _client(provider: str):
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, google_api_key=config.GOOGLE_API_KEY,
                                      max_retries=2, timeout=config.LLM_TIMEOUT_SECONDS)
    from langchain_groq import ChatGroq
    # Groq free tier allows ~8k tokens/minute: low reasoning effort saves tokens, and the SDK's
    # bounded retries honour Groq's retry-after hint so parallel batches queue instead of failing.
    return ChatGroq(model=config.GROQ_MODEL, api_key=config.GROQ_API_KEY, temperature=0.2,
                    reasoning_effort="low", max_retries=5, timeout=config.LLM_TIMEOUT_SECONDS)


def model_name(provider: str) -> str:
    return {"gemini": config.GEMINI_MODEL, "groq": config.GROQ_MODEL}.get(provider, provider)


_PERMANENT_MARKERS = ("401", "403", "api key not valid", "invalid api key", "api_key_invalid",
                      "permission_denied", "not_found", "invalid_api_key")


def _is_permanent(err: Exception) -> bool:
    """Authentication / configuration errors (bad key, unknown model): retrying cannot help."""
    msg = str(err).lower()
    return any(s in msg for s in _PERMANENT_MARKERS)


def _providers() -> list[str]:
    now = time.time()
    return [p for p in config.available_llm_providers() if now - _disabled.get(p, 0) > DISABLE_SECONDS]


def _tokens(msg) -> int:
    usage = getattr(msg, "usage_metadata", None) or {}
    return int(usage.get("total_tokens", 0))


def _run(provider: str, fn):
    """Run one provider call, timing it and logging usage."""
    start = time.time()
    try:
        result = fn()
    except Exception as e:
        storage.log_event(provider, "request", ok=False, ms=(time.time() - start) * 1000, detail=type(e).__name__)
        if _is_permanent(e):
            _disabled[provider] = time.time()
        raise
    raw = result["raw"] if isinstance(result, dict) else result
    storage.log_event(provider, "request", ms=(time.time() - start) * 1000, tokens=_tokens(raw))
    return result


def call_structured(schema, system: str, user: str, mock_fn=None, simulated: bool = False):
    """Ask the model for an instance of `schema`. Returns (object, provider_used, notes)."""
    if simulated or config.MODE == "mock":
        return mock_fn(), "mock-llm", []
    notes, providers = [], _providers()
    for i, provider in enumerate(providers):
        if not storage.has_budget(provider):
            notes.append(f"{provider}: internal daily budget reached")
            continue
        messages = [SystemMessage(system), HumanMessage(user)]
        runnable = _client(provider).with_structured_output(schema, include_raw=True)
        for attempt in range(2):  # 1 corrective retry for malformed output
            try:
                out = _run(provider, lambda: runnable.invoke(messages))
            except Exception as e:
                notes.append(f"{provider} error: {type(e).__name__}")
                break
            if out.get("parsed") is not None:
                return out["parsed"], provider, notes
            err = str(out.get("parsing_error"))[:300]
            notes.append(f"{provider} returned malformed output (attempt {attempt + 1})")
            messages = messages + [HumanMessage(
                f"Your previous answer did not match the required schema ({err}). Answer again with valid output only.")]
        if i + 1 < len(providers):
            storage.log_event(provider, "fallback", ok=False, detail=f"structured {schema.__name__} -> {providers[i + 1]}")
            notes.append(f"fallback {provider} -> {providers[i + 1]}")
    raise LLMUnavailable("All LLM providers failed: " + "; ".join(notes or ["no provider configured"]))


def call_with_tools(tools, system: str, user: str, mock_fn=None, simulated: bool = False):
    """Let the model decide which tool calls to make. Returns (AIMessage, provider_used, notes)."""
    if simulated or config.MODE == "mock":
        return mock_fn(), "mock-llm", []
    notes, providers = [], _providers()
    for i, provider in enumerate(providers):
        if not storage.has_budget(provider):
            notes.append(f"{provider}: internal daily budget reached")
            continue
        try:
            msg = _run(provider, lambda: _client(provider).bind_tools(tools).invoke(
                [SystemMessage(system), HumanMessage(user)]))
            if isinstance(msg, AIMessage) and msg.tool_calls:
                return msg, provider, notes
            notes.append(f"{provider} made no tool call")
        except Exception as e:
            notes.append(f"{provider} error: {type(e).__name__}")
        if i + 1 < len(providers):
            storage.log_event(provider, "fallback", ok=False, detail=f"tool calling -> {providers[i + 1]}")
            notes.append(f"fallback {provider} -> {providers[i + 1]}")
    raise LLMUnavailable("All LLM providers failed to produce tool calls: " + "; ".join(notes or ["none configured"]))
