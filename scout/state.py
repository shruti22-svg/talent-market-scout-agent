"""The typed graph state - everything the agent knows, field by field.

Fields with a reducer (Annotated[..., operator.add] / add_messages) are APPENDED to
when a node returns them; all other fields are simply overwritten."""
import operator
from typing import Annotated, Optional, TypedDict

from langgraph.graph.message import add_messages


class ScoutState(TypedDict, total=False):
    # --- Step 1: intake ---------------------------------------------------
    request: str                    # raw hiring request typed by the user
    data_mode: str                  # "live" (real APIs) or "simulated" (offline demo/tests)
    role: Optional[str]             # e.g. "Data Analyst"
    location: Optional[str]         # e.g. "Bangalore"
    country_code: Optional[str]     # e.g. "in"
    seniority: Optional[str]
    work_mode: str                  # any | remote | hybrid | onsite
    currency: Optional[str]         # currency the brief reports pay in
    assumptions: list[str]          # latest assumptions from intake (overwritten)

    # --- Step 2: human-in-the-loop clarification --------------------------
    is_clear: bool                  # routing decision #1: clarify or skip
    questions: list[str]            # 1-3 questions to ask the user
    qa_log: Annotated[list[dict], operator.add]   # [{question, answer}] appended each round
    clarify_rounds: int             # bounded to MAX_CLARIFY_ROUNDS

    # --- Step 3: plan + fetch ---------------------------------------------
    plan: dict                      # SearchPlan (after optional user edits)
    messages: Annotated[list, add_messages]       # tool-calling conversation (AI + Tool messages)
    postings: list[dict]            # deduplicated, relevant postings (overwritten by collect)
    sources: Annotated[list[dict], operator.add]  # provenance of every fetch (provider, cache, time)
    total_reported: int             # largest total count the API reported for our searches
    broaden_count: int              # routing decision #2: retries used (max 2)
    fetch_failed: bool              # True if every provider call in the last round failed

    # --- Step 4: analysis -------------------------------------------------
    stats: dict                     # deterministic demand + salary stats (+ skills after merge)
    batch_results: Annotated[list[dict], operator.add]  # one entry per parallel batch (Send API)

    # --- Step 5: output ---------------------------------------------------
    brief: dict                     # final MarketBrief as a dict (JSON report)
    notes: Annotated[list[str], operator.add]     # execution notes for the run log
