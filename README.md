# 🔎 Talent Market Scout Agent

[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://shruti22-talent-market-scout.streamlit.app/)

**Live deployment:** https://shruti22-talent-market-scout.streamlit.app/

A human-in-the-loop AI agent, built with **LangGraph** and **LangChain**, that turns a hiring request
(e.g. *"Data Analyst, Bangalore"* or *"Engineer, Texas"*) into an evidence-backed talent market brief:
how many jobs are open, what they pay, which skills employers want, and how hard the role will be to hire.

- **Real data:** job postings from the [Adzuna API](https://developer.adzuna.com/) (Jooble as optional fallback).
- **Real agent:** a LangGraph `StateGraph` with typed state, two routing decisions, `interrupt()` pauses,
  `Command(resume=...)`, a SQLite checkpointer, model-driven tool calling, parallel `Send` batches and a long-term `Store`.
- **Trustworthy numbers:** every statistic is computed in Python from the fetched postings; the LLM writes the
  narrative through Pydantic structured output and its confidence tags are capped by evidence counts.

---

## Quick start (local)

Requires Python 3.11+ (tested on 3.11).

```bash
git clone https://github.com/shruti22-svg/talent-market-scout-agent.git
cd talent-market-scout-agent
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then paste your own keys into .env (see "API keys")
streamlit run app.py        # opens http://localhost:8501
```

No keys? Choose **"Offline demo (simulated data)"** in the sidebar, or run with `SCOUT_MODE=mock`. Simulated
results are labelled *SIMULATED* everywhere.

Command-line runs (used to produce `samples/`):

```bash
python run_cli.py "Data Analyst, Bangalore"                                  # interactive pauses
python run_cli.py "Engineer, Texas" --answers "Software engineer" "Austin" --approve --save samples/demo
python run_cli.py "Data Analyst, Bangalore" --simulated                       # offline
```

Tests (fully mocked - no network, no quota used):

```bash
python -m pytest -q
```

## API keys

| Variable | Needed? | Where to get it (free) |
|---|---|---|
| `GOOGLE_API_KEY` | primary LLM | https://aistudio.google.com/apikey |
| `GROQ_API_KEY` | fallback LLM (recommended) | https://console.groq.com/keys |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | primary job data | https://developer.adzuna.com/ |
| `JOOBLE_API_KEY` | optional fallback job data + more countries | https://jooble.org/api/about |

Keys live only in `.env` (git-ignored) locally, or in the hosting platform's secrets when deployed.
They are never sent to the browser and never written to logs.

## How it works

### Agent workflow (the LangGraph graph)

```mermaid
flowchart TD
    S([START]) --> I[intake<br/>LLM -> IntakeResult]
    I -->|request unclear<br/>and rounds < 2| C[[clarify<br/>interrupt: 1-3 questions]]
    C -->|Command resume=answers| I
    I -->|clear| P[plan_search<br/>LLM -> SearchPlan]
    P --> R[[review_plan<br/>interrupt: approve / edit plan]]
    R --> F[agent_fetch<br/>LLM decides search_jobs tool calls]
    F -->|tool calls| T[tools<br/>ToolNode runs search_jobs]
    F -->|no tool call| CO
    T --> CO[collect<br/>relevance filter + dedupe]
    CO -->|too few postings<br/>and retries < 2| B[broaden]
    B --> F
    CO -->|enough, or 2 retries used,<br/>or all providers failed| ST[compute_stats<br/>Python: demand + salary]
    ST -->|Send x N batches| AB[analyse_batch<br/>LLM -> BatchSkills, in parallel]
    ST -->|0 postings| W
    AB --> M[merge_skills<br/>count once per posting]
    M --> W[write_brief<br/>LLM -> BriefDraft + Store memory]
    W --> E([END: JSON + Markdown brief])
```

The two core routing decisions are `route_after_intake` (clarify or skip) and
`route_after_collect` (enough postings, or broaden and fetch again - at most twice).

### System architecture

```mermaid
flowchart LR
    U[Browser - Streamlit UI<br/>app.py] -->|stream / Command resume| G[LangGraph agent<br/>scout/graph.py]
    CLI[run_cli.py] --> G
    G <--> CP[(SQLite checkpointer<br/>graph state per thread)]
    G <--> MS[(SQLite Store<br/>user preferences)]
    G --> L[llm.py]
    L -->|primary| GEM[Gemini API]
    L -->|fallback| GRQ[Groq API]
    G --> TL[tools.py: @tool search_jobs]
    TL --> J[jobs_api.py]
    J -->|primary| ADZ[Adzuna API]
    J -->|fallback| JOO[Jooble API]
    J <--> CA[(SQLite cache + usage log<br/>storage.py)]
    L --> CA
    G --> AN[analysis.py<br/>deterministic stats]
    G --> RP[report.py<br/>Markdown]
```

### Project structure

```
app.py              Streamlit UI (request form, pauses, dashboard, downloads, usage monitor)
run_cli.py          Command-line runner, used to create samples/
scout/
  config.py         All settings from environment variables, execution modes
  state.py          Typed graph state (TypedDict), field by field
  evaluation.py     Skill accuracy check: labelling sheet, precision / recall / F1, keyword baseline
  schemas.py        Pydantic models: LLM outputs + the final MarketBrief
  graph.py          Nodes, routing functions, prompts, graph assembly, persistence
  tools.py          The @tool search_jobs bound to the LLM
  llm.py            Gemini -> Groq fallback, malformed-output retry, usage logging
  jobs_api.py       Adzuna + Jooble clients, retries/backoff, cache, provider fallback
  analysis.py       Dedupe, relevance, salary normalisation, stats, skills, confidence rules
  storage.py        SQLite cache, usage events, request budgets
  report.py         Markdown rendering + no-LLM template brief
  mock_llm.py       SIMULATED LLM for tests / offline demo
  mock_data.py      SIMULATED postings for tests / offline demo
tests/              62 pytest tests (mocked)
samples/            Two genuine live runs (JSON + Markdown + transcript)
docs/               One-page technical write-up
```

## Key design decisions

| Decision | Why |
|---|---|
| Python computes every number; the LLM only extracts skills and writes prose | "Every number traces back to real postings"; LLMs are unreliable at arithmetic |
| One `search_jobs` tool that takes a list of title variants | The model still chooses titles, location, recency and volume, but one LLM call covers all variants - fewer tokens and requests |
| Adzuna `title_only` search + relevance filter | Keeps postings about the actual role (plain keyword search matched unrelated jobs) |
| Batches of 40 postings fanned out with `Send` | Stays inside the context window and free-tier token limits; batches run in parallel |
| Confidence = min(LLM's tag, evidence rule) | The model may be more cautious than the data, never more confident |
| SQLite for checkpoints, memory, cache and usage | Zero setup, survives restarts, enough for a single-instance demo |
| Streamlit | One Python process for UI + agent, free hosting, easy to explain |

**Confidence thresholds** (`analysis.confidence_for`): **High** >= 30 supporting postings *and* >= 50 analysed;
**Medium** >= 10 supporting postings; **Low** otherwise. 30 is a common rule of thumb for a stable median/share;
below 10 a single employer can swing the result.

**Salary normalisation:** midpoint of min/max -> yearly (hour x2080, day x260, week x52, month x12). If the provider
does not state the period it is inferred from magnitude with per-currency cut-offs (e.g. ₹11,00,000 is yearly but
₹50,000 is monthly; £500 is a day rate). Adzuna's *predicted* salaries are excluded from "disclosed".
Pay is reported in the user's currency (remembered across runs) or the country's currency; conversions use an
approximate reference FX table and are flagged in the run notes. Implausible values (<$1k or >$2M a year) are dropped.

## Measuring the AI's accuracy

After a live run, open **Check the AI's accuracy** under the brief. It samples up to 50 postings (fixed seed), and gives
a sheet to label by hand plus the AI's answers in a separate file, so the labels stay unbiased. Uploading both gives:

- **Precision:** of the skills the AI listed, how many were right.
- **Recall:** of the skills really in the posting, how many the AI found.
- **F1:** one number that balances the two.
- The same scores for plain keyword search, to show whether the AI is actually better than a simple method.

The sheet shows exactly the text the AI reads (title + first 400 characters), and both sides use the same skill
normalisation, so "Postgres" and "PostgreSQL" count as a match.

## Execution modes

| `SCOUT_MODE` | LLM + job data | Budgets |
|---|---|---|
| `mock` | simulated (no network) | n/a - used by the test suite |
| `live` | real APIs (development) | reserve (`EVAL_RESERVE_PCT`, default 30%) is **held back** |
| `demo` | real APIs (demo) | full budget; per-session and daily run limits |

In `live`/`demo` the sidebar also offers an explicitly labelled **Offline demo (simulated data)** in case
live services are down. Simulated or cached data is never shown as fresh live data: the brief shows the provider,
whether each search was cached, and its retrieval time.

## Quota protection and monitoring

- Job searches are cached in SQLite for `CACHE_TTL_HOURS` (default 12 h), keyed by normalised parameters; expired entries are never reused.
- Internal daily request budgets per provider; a provider over budget is skipped (LLM) or refused (jobs).
- Bounded retries with exponential backoff and `Retry-After`; 400/401/403/404 are never retried; a bad LLM key disables that provider for the process.
- Per-session (`MAX_RUNS_PER_SESSION`) and global daily (`MAX_RUNS_PER_DAY`) live-run limits, plus a duplicate-submit guard.
- The **API usage monitor** tab shows requests, failures, average latency, tokens, cache hits/misses, fallbacks and remaining *internal* allowance per provider. These are our own counters, not official provider quotas.

## Deploy (Streamlit Community Cloud, free)

**Live deployment:** https://shruti22-talent-market-scout.streamlit.app/

1. Push this repository to a **public** GitHub repo (without `.env`).
2. Go to https://share.streamlit.io -> *Create app* -> pick the repo, branch `main`, main file `app.py`,
   *Advanced settings* -> Python 3.11.
3. In *Secrets* paste (TOML):
   ```toml
   SCOUT_MODE = "demo"
   GOOGLE_API_KEY = "..."
   GROQ_API_KEY = "..."
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   ```
   Streamlit exposes root-level secrets as environment variables, which `scout/config.py` reads.
4. Deploy, then open the URL in a private browser window and run one request.

Streamlit Cloud's disk is ephemeral: checkpoints, cache and usage counters reset when the app restarts or sleeps.
Each browser session still has its own thread, so concurrent users never see each other's runs.

## Known limitations

- **Adzuna returns description snippets (~500 characters), not full job ads**, so skill counts are lower bounds and
  can include generic terms. Demand and salary numbers are unaffected.
- Salary disclosure is often low. When fewer than 10 postings disclose pay, the median and pay band are hidden and the reason is shown.
- Pay-period inference is heuristic when the provider does not state the period.
- FX conversion uses fixed approximate rates (only applied when currencies differ).
- Adzuna covers 19 countries; other countries need `JOOBLE_API_KEY` (the Jooble client is unit-tested with mocked responses but has not been run live, because no key was available).
- Groq's free tier allows ~8k tokens/minute, so in Groq-only fallback a run takes 1-2 minutes and a skill batch may fall back to keyword extraction (noted in the brief).
- `MAX_POSTINGS` (250) caps a run. "Most for one title" is the largest count the API reported for a single title;
  postings analysed combine several titles without duplicates, so they can be higher.
- Single-instance SQLite storage: fine for a demo, not for many concurrent servers.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "All LLM providers failed" | Check `GOOGLE_API_KEY` / `GROQ_API_KEY`; see the usage monitor for errors; use the offline demo meanwhile |
| "No configured jobs provider covers country 'xx'" | Adzuna does not cover that country - add `JOOBLE_API_KEY` |
| "internal daily request budget reached" | Raise `*_DAILY_BUDGET` or wait until tomorrow (counters are per UTC day) |
| Gemini 404 "model no longer available" | Set `GEMINI_MODEL` to a current model (e.g. `gemini-3.5-flash-lite`) |
| Run stopped mid-way | Press **Retry last step** - the checkpoint resumes from the last completed node |
| Want a clean slate | Stop the app and delete the `data/` folder |

## Repository contents

- `samples/01_clear_request_data_analyst_bangalore/` and `samples/02_ambiguous_request_engineer_texas/` - sample live runs
- `docs/WRITEUP.md` - one-page technical write-up
