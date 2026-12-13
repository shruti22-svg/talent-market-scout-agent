# Talent Market Scout Agent - Technical Write-up

**Architecture.** The agent is a LangGraph `StateGraph` over a typed `ScoutState` (TypedDict) grouped by stage:
intake (role, location, country, seniority, currency, assumptions), clarification (`is_clear`, questions,
`qa_log`, rounds), fetching (plan, tool messages, postings, sources, `broaden_count`), analysis (stats,
`batch_results`) and output (brief, notes). List fields that several nodes or parallel branches add to use
`operator.add` reducers; everything else is overwritten. Twelve nodes follow the reference flow:
`intake -> clarify? -> plan_search -> review_plan -> agent_fetch -> tools -> collect -> broaden? -> compute_stats
-> analyse_batch x N -> merge_skills -> write_brief`. Two key decisions are explicit routing functions:
`route_after_intake` (clarify or skip) and `route_after_collect` (enough postings, or broaden - at most twice, and
never when every provider failed). I split responsibilities deliberately: **the LLM** interprets language,
plans titles, chooses tool-call arguments, extracts skills and writes prose, always through Pydantic structured
output; **Python** does everything numeric (dedupe, salary normalisation, median/middle-50%, disclosure,
top employers, skill counting once per posting) so every number traces to real postings. Confidence tags are the
lower of the model's tag and an evidence rule (High >= 30 postings and >= 50 analysed, Medium >= 10, else Low).
Gemini 3.5 Flash-Lite is primary and Groq gpt-oss-120b the automatic fallback; Adzuna is the jobs source with
Jooble as optional fallback. SQLite backs the checkpointer, the long-term Store (remembers currency and
country per profile), a 12-hour job-data cache and a usage/budget log shown in the UI.

**Human-in-the-loop.** `clarify` calls `interrupt({"type": "clarify", "questions": [...]})` when the request is
ambiguous (generic role such as "Engineer", or a region such as "Texas"); `review_plan` calls `interrupt` with the
search plan so the user can edit titles, location, recency or volume before any API call. The checkpointer saves
state per `thread_id`; the UI or CLI resumes with `Command(resume=answers)` on the same thread, LangGraph re-enters
the paused node and `interrupt()` returns the answers. Clarification is bounded to two rounds; vague answers lead
to recorded assumptions. Each browser session has its own thread, and a run survives page refreshes and server
restarts (tested by rebuilding the graph on the same SQLite file).

**Failure modes (honest).** (1) Adzuna returns ~500-character description snippets, so skill counts are lower
bounds and sometimes include generic terms ("AI", "Reporting"); demand and pay are unaffected. (2) Salary
disclosure is low (9.5% in the Bangalore sample), so medians can rest on a handful of postings - the brief tags
these Low/Medium. (3) When a provider omits the pay period I infer it from magnitude; my first version misread
INR annual salaries as monthly (found in a live run and fixed with per-currency cut-offs) - edge cases remain.
(4) Broadening may add adjacent titles (e.g. "Application Engineer"), slightly changing the population; the
run notes list every searched title. (5) The LLM chooses tool arguments and once asked for fewer results than
available; the prompt now states the per-title size. (6) In Groq-only fallback, the 8k tokens/minute free limit
slows runs to 1-2 minutes and can push one skill batch to keyword extraction (flagged in notes). (7) If every
jobs provider fails the brief says "data unavailable" with no outlook rather than inventing one. (8) Jooble is
unit-tested with mocked responses but not exercised live (no key yet).

**What's next.** Fetch full job descriptions where provider terms allow, to make skill shares meaningful; a small
hand-labelled evaluation set to measure skill-extraction precision/recall and prompt changes; live FX rates;
time-series tracking (weekly snapshots to show whether demand is rising); Postgres checkpointer/Store for
multi-instance hosting; LangSmith tracing; and richer outlook signals (postings per employer over time, salary
growth) once historical data exists.
