"""LLM fallback tests with fake model clients (no network): Gemini -> Groq on errors,
malformed structured output, permanent auth errors, budgets, and total failure."""
import pytest
from langchain_core.messages import AIMessage

from scout import config, llm, storage
from scout.llm import LLMUnavailable, call_structured, call_with_tools
from scout.schemas import SearchPlan

PLAN = SearchPlan(titles=["Data Analyst"], location="Pune", country_code="in")


class FakeModel:
    """Mimics the bits of a LangChain chat model that llm.py uses."""

    def __init__(self, behaviour):
        self.behaviour = behaviour  # list of: "ok", "malformed", Exception instance
        self.calls = 0

    def _next(self):
        self.calls += 1
        b = self.behaviour[min(self.calls - 1, len(self.behaviour) - 1)]
        if isinstance(b, Exception):
            raise b
        return b

    def with_structured_output(self, schema, include_raw=False):
        model = self

        class R:
            def invoke(self, messages):
                b = model._next()
                return {"raw": AIMessage(content=""), "parsed": PLAN if b == "ok" else None,
                        "parsing_error": None if b == "ok" else "bad json"}
        return R()

    def bind_tools(self, tools):
        model = self

        class R:
            def invoke(self, messages):
                b = model._next()
                calls = [{"name": "search_jobs", "args": {"titles": ["x"]}, "id": "1"}] if b == "ok" else []
                return AIMessage(content="", tool_calls=calls)
        return R()


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(config, "MODE", "demo")
    monkeypatch.setattr(config, "GOOGLE_API_KEY", "g")
    monkeypatch.setattr(config, "GROQ_API_KEY", "q")
    models = {}
    monkeypatch.setattr(llm, "_client", lambda provider: models[provider])
    return models


def test_primary_success_uses_gemini(fakes):
    fakes["gemini"], fakes["groq"] = FakeModel(["ok"]), FakeModel(["ok"])
    obj, provider, _ = call_structured(SearchPlan, "s", "u")
    assert provider == "gemini" and obj == PLAN and fakes["groq"].calls == 0


def test_rate_limit_falls_back_to_groq(fakes):
    fakes["gemini"], fakes["groq"] = FakeModel([RuntimeError("429 RESOURCE_EXHAUSTED")]), FakeModel(["ok"])
    _, provider, notes = call_structured(SearchPlan, "s", "u")
    assert provider == "groq" and any("fallback gemini -> groq" in n for n in notes)
    assert storage.count_today("gemini", "fallback") == 1


def test_malformed_output_retried_once_then_fallback(fakes):
    fakes["gemini"], fakes["groq"] = FakeModel(["malformed", "malformed"]), FakeModel(["ok"])
    _, provider, notes = call_structured(SearchPlan, "s", "u")
    assert fakes["gemini"].calls == 2 and provider == "groq"
    fakes["gemini"] = FakeModel(["malformed", "ok"])                   # corrective retry succeeds
    _, provider, _ = call_structured(SearchPlan, "s", "u")
    assert provider == "gemini"


def test_auth_error_disables_provider(fakes):
    fakes["gemini"], fakes["groq"] = FakeModel([RuntimeError("401 API key not valid")]), FakeModel(["ok"])
    call_structured(SearchPlan, "s", "u")
    call_structured(SearchPlan, "s", "u")
    assert fakes["gemini"].calls == 1                                   # not retried on second call
    assert "gemini" in llm._disabled


def test_all_providers_fail_raises(fakes):
    fakes["gemini"], fakes["groq"] = FakeModel([RuntimeError("503")]), FakeModel([RuntimeError("503")])
    with pytest.raises(LLMUnavailable):
        call_structured(SearchPlan, "s", "u")


def test_budget_exhausted_skips_provider(fakes, monkeypatch):
    monkeypatch.setitem(config.DAILY_BUDGET, "gemini", 0)
    fakes["gemini"], fakes["groq"] = FakeModel(["ok"]), FakeModel(["ok"])
    _, provider, _ = call_structured(SearchPlan, "s", "u")
    assert provider == "groq" and fakes["gemini"].calls == 0


def test_tool_calling_fallback_when_no_tool_call(fakes):
    fakes["gemini"], fakes["groq"] = FakeModel(["none"]), FakeModel(["ok"])
    msg, provider, _ = call_with_tools([], "s", "u")
    assert provider == "groq" and msg.tool_calls


def test_transient_error_does_not_disable_provider(fakes):
    fakes["gemini"], fakes["groq"] = FakeModel([RuntimeError("503 permission check service busy"), "ok"]), \
        FakeModel(["ok"])
    call_structured(SearchPlan, "s", "u")
    assert "gemini" not in llm._disabled
