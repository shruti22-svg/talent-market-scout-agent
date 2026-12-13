"""Agent behaviour tests (mock LLM + simulated postings): routing, interrupts, resume,
checkpoint persistence, broadening, batching, memory and session isolation."""
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout import config
from scout.graph import analyse_batch, build_graph
from scout.schemas import MarketBrief
from tests.conftest import new_thread, run_to_end


def test_clear_request_skips_clarification(graph):
    out, pauses = run_to_end(graph, "Data Analyst, Bangalore")
    assert [p["type"] for p in pauses] == ["review_plan"]          # no clarify pause
    brief = MarketBrief(**out["brief"])                             # validates the whole schema
    assert brief.role == "Data Analyst" and brief.location == "Bangalore"
    assert brief.data_mode == "simulated"
    assert brief.run_notes.questions_and_answers == []


def test_ambiguous_request_pauses_and_resumes_same_thread(graph):
    thread = new_thread()
    out = graph.invoke({"request": "Engineer, Texas", "data_mode": "simulated"}, thread)
    pause = out["__interrupt__"][0].value
    assert pause["type"] == "clarify" and 1 <= len(pause["questions"]) <= 3
    assert graph.get_state(thread).next == ("clarify",)             # paused AT the clarify node
    out = graph.invoke(Command(resume=["Software engineer", "Austin"]), thread)
    assert out["__interrupt__"][0].value["type"] == "review_plan"
    out = graph.invoke(Command(resume={"action": "approve"}), thread)
    b = out["brief"]
    assert b["location"] == "Austin" and b["role"] == "Software engineer"
    assert [qa["answer"] for qa in b["run_notes"]["questions_and_answers"]] == ["Software engineer", "Austin"]


def test_vague_answers_are_bounded_and_proceed_with_assumptions(graph):
    out, pauses = run_to_end(graph, "Engineer", answers=["not sure", "anywhere"])
    clarify_pauses = [p for p in pauses if p["type"] == "clarify"]
    assert len(clarify_pauses) <= config.MAX_CLARIFY_ROUNDS
    assert "brief" in out


def test_checkpoint_survives_restart(tmp_path):
    """Pause, throw the graph away (app restart), rebuild from the same SQLite file, resume."""
    db = tmp_path / "cp.db"
    thread = new_thread()
    g1 = build_graph(SqliteSaver(sqlite3.connect(db, check_same_thread=False)), InMemoryStore())
    g1.invoke({"request": "Engineer, Texas", "data_mode": "simulated"}, thread)
    del g1
    g2 = build_graph(SqliteSaver(sqlite3.connect(db, check_same_thread=False)), InMemoryStore())
    assert g2.get_state(thread).interrupts[0].value["type"] == "clarify"
    out = g2.invoke(Command(resume=["Civil engineer", "Houston"]), thread)
    out = g2.invoke(Command(resume={"action": "approve"}), thread)
    assert out["brief"]["location"] == "Houston"


def test_plan_edit_is_applied_and_invalid_edit_ignored(graph):
    out, _ = run_to_end(graph, "Data Analyst, Bangalore", plan_edit={"titles": ["BI Analyst"], "max_days_old": 14})
    assert out["plan"]["titles"] == ["BI Analyst"] and out["plan"]["max_days_old"] == 14
    assert any("edited" in n for n in out["notes"])
    out, _ = run_to_end(graph, "Data Analyst, Bangalore", plan_edit={"max_days_old": 999})
    assert out["plan"]["max_days_old"] == 30
    assert any("invalid edit ignored" in n for n in out["notes"])


def test_plan_review_can_be_disabled(graph):
    out, pauses = run_to_end(graph, "Data Analyst, Bangalore", thread=new_thread(review_plan=False))
    assert pauses == [] and "brief" in out


def test_zero_postings_broadens_twice_then_reports_honestly(graph):
    out, _ = run_to_end(graph, "nichexyz specialist, Bangalore")
    assert out["broaden_count"] == config.MAX_BROADEN_RETRIES == 2
    b = out["brief"]
    assert b["run_notes"]["postings_analysed"] == 0
    assert b["market_stats"]["salary"]["median"] is None
    assert "No job postings" in b["summary"]


def test_few_postings_broadens_at_most_twice(graph):
    out, _ = run_to_end(graph, "rare falconer, Bangalore")
    assert 0 < len(out["postings"]) < config.MIN_POSTINGS or out["broaden_count"] <= 2
    assert out["broaden_count"] <= 2
    assert any("broaden" in n for n in out["notes"])


def test_more_than_200_postings_are_batched_and_capped(graph):
    out, _ = run_to_end(graph, "bulk tester, Bangalore")
    n = len(out["postings"])
    assert 200 < n <= config.MAX_POSTINGS
    expected_batches = -(-n // config.BATCH_SIZE)
    assert len(out["batch_results"]) == expected_batches                 # one Send per batch
    assert out["brief"]["market_stats"]["top_skills"][0]["postings"] <= n  # once per posting


def test_duplicates_removed(graph):
    out, _ = run_to_end(graph, "Data Analyst, Bangalore")
    ids = [p["id"] for p in out["postings"]]
    assert len(ids) == len(set(ids))
    assert not any(i.endswith("-dup") for i in ids)


def test_brief_confidence_backed_by_evidence(graph):
    out, _ = run_to_end(graph, "rare falconer, Bangalore")
    n = out["brief"]["run_notes"]["postings_analysed"]
    for ins in out["brief"]["insights"]:
        assert ins["evidence_count"] <= n
        if ins["evidence_count"] < 10:
            assert ins["confidence"] == "Low"


def test_long_term_memory_remembers_currency_across_runs():
    store = InMemoryStore()
    from langgraph.checkpoint.memory import InMemorySaver
    g = build_graph(InMemorySaver(), store)
    run_to_end(g, "Data Analyst, Bangalore")
    store.put(("preferences", "tester"), "profile",
              {**store.get(("preferences", "tester"), "profile").value, "currency_by_country": {"in": "USD"}})
    out, _ = run_to_end(g, "Data Analyst, Bangalore")                     # new thread, same user
    assert out["brief"]["market_stats"]["salary"]["currency"] == "USD"
    assert store.get(("preferences", "tester"), "profile").value["runs"] == 2
    out, _ = run_to_end(g, "Software engineer, London")                   # other country: not leaked
    assert out["brief"]["market_stats"]["salary"]["currency"] == "GBP"


def test_profile_names_with_dots_or_blank_do_not_crash(graph):
    for name in ["john.doe", "", "  "]:
        out, _ = run_to_end(graph, "Data Analyst, Bangalore", thread=new_thread(user_id=name))
        assert "brief" in out


def test_non_dict_plan_edit_is_treated_as_approval(graph):
    thread = new_thread()
    graph.invoke({"request": "Data Analyst, Bangalore", "data_mode": "simulated"}, thread)
    out = graph.invoke(Command(resume={"plan": "titles=BI"}), thread)
    assert "brief" in out


def test_location_edit_flows_into_brief(graph):
    out, _ = run_to_end(graph, "Data Analyst, Bangalore", plan_edit={"location": "London", "country_code": "gb"})
    assert out["brief"]["location"] == "London"
    assert out["brief"]["market_stats"]["salary"]["currency"] == "GBP"


def test_sessions_are_isolated(graph):
    t1, t2 = new_thread(), new_thread()
    graph.invoke({"request": "Engineer, Texas", "data_mode": "simulated"}, t1)
    graph.invoke({"request": "Data Analyst, Bangalore", "data_mode": "simulated"}, t2)
    assert graph.get_state(t1).values["request"] == "Engineer, Texas"
    assert graph.get_state(t2).values["request"] == "Data Analyst, Bangalore"
    assert graph.get_state(t1).interrupts[0].value["type"] == "clarify"
    assert graph.get_state(t2).interrupts[0].value["type"] == "review_plan"


def test_batch_falls_back_to_keywords_when_llm_unavailable(monkeypatch):
    from scout import graph as graph_module
    from scout.llm import LLMUnavailable

    def boom(*a, **k):
        raise LLMUnavailable("all down")
    monkeypatch.setattr(graph_module, "call_structured", boom)
    out = analyse_batch({"batch": [{"id": "x", "title": "Analyst", "description": "SQL and Python"}],
                         "batch_index": 0, "data_mode": "live"})
    assert set(out["batch_results"][0]["skills"]["x"]) == {"SQL", "Python"}
    assert "keyword-fallback" in out["notes"][0]


def test_model_without_tool_call_is_recovered(graph, monkeypatch):
    from langchain_core.messages import AIMessage
    from scout import mock_llm
    monkeypatch.setattr(mock_llm, "tool_calls", lambda plan, n: AIMessage(content="I won't call tools"))
    out, _ = run_to_end(graph, "Data Analyst, Bangalore")
    assert len(out["postings"]) > 0
    assert any("no tool call" in n for n in out["notes"])


def test_all_job_providers_failing_gives_honest_failure(graph, monkeypatch):
    from scout import tools
    from scout.jobs_api import ProviderError

    def down(*a, **k):
        raise ProviderError("All jobs providers failed - adzuna: HTTP 503")
    monkeypatch.setattr(tools, "search_postings", down)
    out, _ = run_to_end(graph, "Data Analyst, Bangalore")
    b = out["brief"]
    assert b["status"] == "data_unavailable" and b["hiring_outlook"] is None
    assert "could not be retrieved" in b["summary"] and b["insights"] == []
    assert out.get("broaden_count", 0) == 0          # failures are not "too few postings": no broadening
