"""Test setup: everything runs in MOCK mode against a throwaway database,
so the test suite never touches a live API or spends quota."""
import os
import uuid

os.environ["SCOUT_MODE"] = "mock"

import pytest  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.store.memory import InMemoryStore  # noqa: E402
from langgraph.types import Command  # noqa: E402

from scout import config, jobs_api, llm, storage  # noqa: E402
from scout.graph import build_graph  # noqa: E402


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    storage.reset_for_tests(tmp_path)
    monkeypatch.setattr(config, "MODE", "mock")
    monkeypatch.setattr(jobs_api, "BACKOFF_SECONDS", 0)
    llm._disabled.clear()
    yield


@pytest.fixture
def graph():
    return build_graph(InMemorySaver(), InMemoryStore())


def new_thread(**extra):
    return {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": "tester", **extra}}


def run_to_end(graph, request, answers=None, plan_edit=None, thread=None):
    """Drive a run through every pause. Returns (final_state, list_of_pause_payloads)."""
    thread = thread or new_thread()
    pauses = []
    out = graph.invoke({"request": request, "data_mode": "simulated"}, thread)
    while "__interrupt__" in out:
        pause = out["__interrupt__"][0].value
        pauses.append(pause)
        if pause["type"] == "clarify":
            resume = (answers or []).copy() if answers is not None else ["not sure"]
        else:
            resume = {"action": "approve", "plan": plan_edit} if plan_edit else {"action": "approve"}
        out = graph.invoke(Command(resume=resume), thread)
    return out, pauses
