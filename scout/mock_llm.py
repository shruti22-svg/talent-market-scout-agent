"""SIMULATED LLM used ONLY in mock/test mode (and the labelled offline demo).
It returns the same Pydantic objects / tool calls a real model would, using simple
rules, so graph routing, interrupts, batching and reports can be tested for free.
It is never used in live mode."""
import re

from langchain_core.messages import AIMessage

from scout.analysis import keyword_skills
from scout.report import template_draft
from scout.schemas import BatchSkills, BriefDraft, IntakeResult, PostingSkills, SearchPlan

_VAGUE_ROLES = {"engineer", "developer", "analyst", "manager", "designer", "consultant", "tech"}
_STATES = {"texas": "us", "california": "us", "florida": "us", "new york state": "us", "karnataka": "in",
           "maharashtra": "in"}
_CITIES = {"bangalore": "in", "bengaluru": "in", "mumbai": "in", "pune": "in", "delhi": "in", "hyderabad": "in",
           "austin": "us", "dallas": "us", "houston": "us", "new york": "us", "london": "gb", "manchester": "gb",
           "sydney": "au", "toronto": "ca", "berlin": "de", "singapore": "sg"}


def intake(request: str, qa_log: list[dict]) -> IntakeResult:
    text = " ".join([request] + [qa["answer"] for qa in qa_log])
    low = text.lower()
    city = next((c for c in _CITIES if c in low), None)
    state = next((s for s in _STATES if s in low), None)
    # role = request text before ' in ' or ',' (very rough, simulation only)
    role_part = re.split(r",| in | at ", request, maxsplit=1)[0].strip()
    answer_roles = [qa["answer"] for qa in qa_log if "role" in qa["question"].lower() or "kind" in qa["question"].lower()]
    role = answer_roles[-1].strip() if answer_roles else role_part
    questions = []
    if not role or role.lower() in _VAGUE_ROLES:
        questions.append(f"Which kind of '{role or 'role'}' do you mean (e.g. software, civil, mechanical)?")
    if not city and state:
        questions.append(f"Should I search the whole of {state.title()} or a specific city?")
    if not city and not state:
        questions.append("Which city or region should I search?")
    whole_state = any("whole" in qa["answer"].lower() or "entire" in qa["answer"].lower() for qa in qa_log)
    location = city.title() if city else (state.title() if state and (whole_state or qa_log) else None)
    clear = not questions or (bool(qa_log) and location is not None and role.lower() not in _VAGUE_ROLES)
    country = _CITIES.get(city) if city else _STATES.get(state) if state else None
    return IntakeResult(role=role or None, location=location, country_code=country,
                        is_clear=clear, clarifying_questions=[] if clear else questions,
                        assumptions=["[SIMULATED LLM] parsed with simple rules"])


def plan(role: str, location: str, country_code: str) -> SearchPlan:
    return SearchPlan(titles=[role, f"Senior {role}"], location=location, country_code=country_code or "us",
                      max_days_old=30, target_postings=150, rationale="[SIMULATED LLM] role + senior variant")


def tool_calls(plan_dict: dict, broaden_count: int) -> AIMessage:
    titles = list(plan_dict["titles"])
    days = plan_dict["max_days_old"]
    location = plan_dict["location"]
    if broaden_count >= 1:
        titles.append(titles[0] + " Associate")
        days = min(90, days * 2)
    if broaden_count >= 2:
        location = plan_dict["country_code"]
    args = {"titles": titles[:4], "location": location, "country_code": plan_dict["country_code"],
            "max_days_old": days, "max_results_per_title": 150}
    return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": args, "id": f"mock-call-{broaden_count}"}])


def batch_skills(batch: list[dict]) -> BatchSkills:
    return BatchSkills(items=[PostingSkills(posting_id=p["id"], skills=keyword_skills(p["title"] + " " + p["description"]))
                              for p in batch])


def brief(role: str, stats: dict) -> BriefDraft:
    return template_draft(role, stats, "the searched location", label="[SIMULATED] ")
