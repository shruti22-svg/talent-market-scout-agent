"""Streamlit web app for the Talent Market Scout agent.

The UI only talks to the compiled LangGraph graph:
  graph.stream(input)                  -> run until finished or paused (interrupt)
  graph.get_state(thread)              -> what to show (pause questions, plan, or brief)
  graph.stream(Command(resume=value))  -> continue the SAME thread after a pause
Each browser session gets its own thread_id, so sessions never share state."""
import json
import time
import uuid

import altair as alt
import pandas as pd
import streamlit as st
from langgraph.types import Command

from scout import config, evaluation, storage
from scout.analysis import salary_is_reliable, thin_salary_note
from scout.graph import build_graph, open_persistence
from scout.llm import LLMUnavailable
from scout.report import to_markdown

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")

STEP_LABELS = {
    "intake": "Understood the hiring request", "clarify": "Received your answers",
    "plan_search": "Drafted a search plan", "review_plan": "Search plan approved",
    "agent_fetch": "Model chose the job-search tool calls", "tools": "Fetched postings from the jobs API",
    "collect": "Filtered and de-duplicated postings", "broaden": "Too few postings - broadening the search",
    "compute_stats": "Computed demand and salary statistics", "analyse_batch": "Analysed a batch of postings (skills)",
    "merge_skills": "Merged batch results", "write_brief": "Wrote the market brief",
}
OUTLOOK_COLOURS = {"Favourable": "green", "Competitive": "orange", "Hard to fill": "red"}


@st.cache_resource
def get_graph():
    """One compiled graph per server process; state is separated by thread_id."""
    return build_graph(*open_persistence())


graph = get_graph()
ss = st.session_state
# The thread id lives in the URL (?run=...) so a page refresh resumes the same checkpointed run.
def _valid_run_id(value) -> bool:
    try:
        return str(uuid.UUID(str(value))) == value
    except ValueError:
        return False


if "thread_id" not in ss:
    url_run = st.query_params.get("run")
    ss.thread_id = url_run if _valid_run_id(url_run) else str(uuid.uuid4())
st.query_params["run"] = ss.thread_id
ss.setdefault("user_id", "guest-" + uuid.uuid4().hex[:6])
ss.setdefault("runs", 0)
ss.setdefault("error", None)
ss.setdefault("request_text", "")
ss.setdefault("last_submit", 0.0)


def thread_config() -> dict:
    return {"configurable": {"thread_id": ss.thread_id, "user_id": ss.user_id,
                             "review_plan": ss.get("review_plan", True)},
            "max_concurrency": 4}  # parallel batch calls, gentle on free-tier rate limits


def run_graph(payload):
    """Stream the graph until it finishes or pauses, showing live progress."""
    ss.error = None
    try:
        with st.status("Agent working...", expanded=True) as status:
            for chunk in graph.stream(payload, thread_config(), stream_mode="updates"):
                for node in chunk:
                    if node != "__interrupt__":
                        status.write("✅ " + STEP_LABELS.get(node, node))
            status.update(label="Step complete", state="complete")
    except LLMUnavailable as e:
        ss.error = f"The AI models are unavailable right now ({e}). Try again later or use the offline demo."
    except Exception as e:  # never show raw tracebacks or secrets to users
        ss.error = f"Unexpected error ({type(e).__name__}). Your progress is saved - press 'Retry last step'."
    st.rerun()


def new_analysis():
    ss.thread_id = str(uuid.uuid4())
    st.query_params["run"] = ss.thread_id
    ss.error = None
    ss.request_text = ""


# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🔎 Talent Market Scout")
    st.caption("LangGraph agent · human-in-the-loop · real job data")
    if config.MODE == "mock":
        st.warning("Server is in MOCK mode: all data is simulated.")
        data_choice = "Offline demo (simulated data)"
    else:
        data_choice = st.radio("Data source", ["Live job data", "Offline demo (simulated data)"],
                               help="Live = real Adzuna postings + real LLM. Offline demo = clearly-labelled "
                                    "simulated data, for when live services are down.")
    ss.review_plan = st.checkbox("Let me review the search plan before fetching", value=True)
    ss.user_id = st.text_input("Profile name (optional)", ss.user_id,
                               help="Preferences such as currency are remembered across runs for this profile.")
    st.button("➕ New analysis", on_click=new_analysis, use_container_width=True)
    st.caption(f"Runs this session: {ss.runs}/{config.MAX_RUNS_PER_SESSION} · server mode: `{config.MODE}`")

tab_scout, tab_monitor, tab_about = st.tabs(["🔎 Scout", "📊 API usage monitor", "ℹ️ How it works"])


# ------------------------------------------------------------- scout views
def request_form():
    st.subheader("What role are you hiring for?")
    st.write("Describe the hiring need in plain words. If something is unclear, the agent will ask you.")
    c1, c2, c3 = st.columns(3)
    for col, example in zip((c1, c2, c3), ("Data Analyst, Bangalore", "Engineer, Texas",
                                            "Senior Python developer in London, pay in GBP")):
        if col.button(f"Try: {example}", use_container_width=True):
            ss.request_text = example
            st.rerun()
    with st.form("request"):
        text = st.text_area("Hiring request", value=ss.request_text, max_chars=500,
                            placeholder="e.g. 'Data Analyst, Bangalore' or 'mid-level civil engineer in Austin, remote ok'")
        submitted = st.form_submit_button("Run analysis", type="primary")
    if not submitted:
        return
    text = " ".join(text.split())
    if len(text) < 3 or not any(ch.isalpha() for ch in text):
        st.error("Please enter a role and (ideally) a location, e.g. 'Data Analyst, Bangalore'.")
        return
    simulated = data_choice.startswith("Offline")
    if not simulated:  # quota protection only matters for live runs
        if ss.runs >= config.MAX_RUNS_PER_SESSION:
            st.error("You have reached the live-run limit for this session. Use the offline demo or come back later.")
            return
        if storage.count_today("app", "run") >= config.MAX_RUNS_PER_DAY:
            st.error("The daily live-run limit for this deployment has been reached. The offline demo still works.")
            return
        if time.time() - ss.last_submit < 5:
            st.warning("Already submitted - please wait a moment.")
            return
        ss.runs += 1
        ss.last_submit = time.time()
        storage.log_event("app", "run", detail="live run")
    run_graph({"request": text, "data_mode": "simulated" if simulated else "live"})


def clarify_form(pause: dict, round_no: int):
    st.info("🤔 The agent needs a bit more detail before searching (human-in-the-loop pause).")
    with st.form(f"clarify-{round_no}"):
        answers = [st.text_input(q, key=f"ans-{round_no}-{i}") for i, q in enumerate(pause["questions"])]
        if st.form_submit_button("Send answers and continue", type="primary"):
            run_graph(Command(resume=answers))


def plan_form(plan: dict):
    st.info("📝 Review the search plan (second human-in-the-loop pause). Edit anything, then approve to fetch postings.")
    if plan.get("rationale"):
        st.caption("Agent's reasoning: " + plan["rationale"])
    with st.form("plan"):
        titles = st.text_area("Job titles to search (one per line, max 4)", "\n".join(plan["titles"]))
        c1, c2, c3, c4 = st.columns(4)
        location = c1.text_input("Location", plan["location"])
        country = c2.text_input("Country code", plan["country_code"], max_chars=2)
        days = c3.number_input("Max posting age (days)", 1, 90, int(plan["max_days_old"]))
        target = c4.number_input("Target postings", 20, 250, int(plan["target_postings"]))
        if st.form_submit_button("Approve plan and fetch postings", type="primary"):
            edited = {"titles": [t.strip() for t in titles.splitlines() if t.strip()] or plan["titles"],
                      "location": location.strip() or plan["location"],
                      "country_code": country.strip().lower() or plan["country_code"],
                      "max_days_old": int(days), "target_postings": int(target)}
            run_graph(Command(resume={"action": "approve", "plan": edited}))


def bar_chart(rows: list[dict], label: str, value: str, title: str):
    if not rows:
        st.caption(f"No data for {title.lower()}.")
        return
    df = pd.DataFrame(rows)
    chart = alt.Chart(df).mark_bar(color="#4F46E5").encode(
        x=alt.X(f"{value}:Q", title="Postings"), y=alt.Y(f"{label}:N", sort="-x", title=None),
        tooltip=list(df.columns)).properties(title=title, height=max(160, 26 * len(df)))
    st.altair_chart(chart, use_container_width=True)


def show_brief(b: dict):
    stats, sal, dem = b["market_stats"], b["market_stats"]["salary"], b["market_stats"]["demand"]
    if b["data_mode"] == "simulated":
        st.warning("⚠️ SIMULATED DATA - this brief uses generated postings for demonstration, not real market data.")
    else:
        live = [s for s in b["data_sources"] if s.get("provider") not in (None, "none")]
        cached = sum(1 for s in live if s.get("cached"))
        providers = ", ".join(sorted({s["provider"] for s in live})) or "none"
        st.success(f"Live job data from **{providers}** · {len(live) - cached} fresh / {cached} cached searches · "
                   f"brief generated {b['generated_at']}")

    st.header(f"{b['role']} · {b['location']}")
    if b.get("status") == "data_unavailable":
        st.error("❌ " + b["summary"])
        st.caption("No statistics were invented. Check the API usage monitor, try again later, or use the offline demo.")
        with st.expander("Execution notes"):
            st.code("\n".join(b["run_notes"]["execution_notes"]), language=None)
        st.button("➕ Start a new analysis", on_click=new_analysis)
        return
    outlook = b["hiring_outlook"]
    st.markdown(f"### Hiring outlook: :{OUTLOOK_COLOURS[outlook['rating']]}[{outlook['rating']}] "
                f"<small>(confidence: {b['outlook_confidence']})</small>", unsafe_allow_html=True)
    st.write(outlook["reason"])
    st.write(b["summary"])

    pay_ok = salary_is_reliable(sal)
    m = st.columns(5)
    m[0].metric("Postings analysed", dem["postings_analysed"])
    m[1].metric("Most for one title", dem["total_reported_by_api"],
                help="The most open matches the jobs API reported for ONE searched title. 'Postings analysed' "
                     "combines several titles without duplicates, so it can be higher than this number.")
    m[2].metric("Last 7 days", dem["posted_last_7_days"], help="Analysed postings created in the last 7 days")
    m[3].metric("Pay disclosed", f"{sal['disclosure_pct']}%", help=f"{sal['disclosed_count']} postings disclose pay")
    m[4].metric(f"Median {sal['currency']}/yr", f"{sal['median']:,}" if pay_ok else "Too few",
                help=None if pay_ok else thin_salary_note(sal))

    c1, c2 = st.columns(2)
    with c1:
        bar_chart(dem["top_employers"], "name", "postings", "Top hiring employers")
    with c2:
        bar_chart(stats["top_skills"], "skill", "postings", "Most requested skills (once per posting)")

    st.subheader("Compensation")
    if pay_ok:
        s = st.columns(4)
        s[0].metric("25th percentile", f"{sal['p25']:,}")
        s[1].metric("Median", f"{sal['median']:,}")
        s[2].metric("75th percentile", f"{sal['p75']:,}")
        s[3].metric("Range", f"{sal['min']:,} - {sal['max']:,}")
        st.caption(f"Yearly {sal['currency']}; middle 50% = 25th-75th percentile. Based on {sal['disclosed_count']} "
                   f"postings that disclose pay (provider estimates excluded; hourly/monthly pay annualised).")
    else:
        st.warning("Median pay is not shown. " + thin_salary_note(sal))

    st.subheader("Insights")
    badge = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "⚪ Low"}
    for i in b["insights"]:
        st.markdown(f"- **{i['dimension'].title()}** - {i['finding']}  \n  {badge[i['confidence']]} confidence · "
                    f"evidence: {i['evidence_count']} postings")

    r = b["recommendations"]
    st.subheader("Recommendations")
    st.markdown(f"- **Suggested job title:** {r['job_title']}\n- **Salary band:** {r['salary_band']}\n"
                f"- **Lead the job description with:** {', '.join(r['top_skills'])}")

    rn = b["run_notes"]
    with st.expander("Run notes: questions, assumptions, sources, execution log"):
        st.markdown("**Questions asked**")
        for qa in rn["questions_and_answers"] or [{"question": "None - the request was clear", "answer": "-"}]:
            st.markdown(f"- Q: {qa['question']}  \n  A: {qa['answer']}")
        st.markdown("**Assumptions**")
        st.write(rn["assumptions"] or ["None"])
        st.markdown("**Data sources** (provider, cache status, retrieval time)")
        st.dataframe(pd.DataFrame(b["data_sources"]), use_container_width=True, hide_index=True)
        st.markdown("**Execution notes**")
        st.code("\n".join(rn["execution_notes"]), language=None)

    d1, d2, d3 = st.columns(3)
    name = f"brief_{b['role']}_{b['location']}".replace(" ", "_")[:60]
    d1.download_button("⬇️ Download JSON report", json.dumps(b, indent=2, ensure_ascii=False),
                       f"{name}.json", "application/json", use_container_width=True)
    d2.download_button("⬇️ Download Markdown report", to_markdown(b), f"{name}.md", "text/markdown",
                       use_container_width=True)
    d3.button("➕ Start a new analysis", on_click=new_analysis, use_container_width=True)


def accuracy_check(values: dict):
    """Lets a human measure how correctly the AI read the skills in THIS run."""
    with st.expander("🎯 Check the AI's accuracy (label by hand, then score)"):
        sample = evaluation.sample_postings(values.get("postings", []))
        st.markdown(f"""
1. Download both files. Do not open the AI answers yet, so they cannot influence you.
2. In the sheet, read each posting and type its skills in `correct_skills`, separated by commas.
   Type `none` if a posting names no skills. Leave a cell empty to skip it.
3. Save it as CSV and upload both files below. This sheet has {len(sample)} postings.""")
        c1, c2 = st.columns(2)
        c1.download_button("⬇️ 1. Labelling sheet (CSV)", evaluation.labelling_sheet(sample).encode("utf-8-sig"),
                           "labelling_sheet.csv", "text/csv", use_container_width=True)
        c2.download_button("⬇️ 2. AI answers (JSON)",
                           json.dumps(evaluation.ai_answers(sample, values.get("batch_results", [])), indent=2),
                           "ai_answers.json", "application/json", use_container_width=True)
        labels = c1.file_uploader("Your filled sheet", type="csv")
        answers = c2.file_uploader("AI answers from the same run", type="json")
        if not (labels and answers):
            return
        try:
            r = evaluation.score(evaluation.read_labels(labels.getvalue()), json.loads(answers.getvalue()))
        except (ValueError, AttributeError, TypeError) as e:
            st.error(f"Could not score these files. {e}")
            return
        st.markdown(f"**Scored on {r['postings_scored']} hand-labelled postings**")
        st.dataframe(pd.DataFrame([
            {"method": name, "precision %": m["precision"], "recall %": m["recall"], "F1 %": m["f1"],
             "right": m["right"], "extra": m["extra"], "missed": m["missed"]}
            for name, m in (("AI model", r["ai"]), ("Keyword search (baseline)", r["keyword_baseline"]))]),
            use_container_width=True, hide_index=True)
        if r["mistakes"]:
            st.caption("Where the AI was wrong")
            st.dataframe(pd.DataFrame(r["mistakes"]), use_container_width=True, hide_index=True)


with tab_scout:
    if ss.error:
        st.error(ss.error)
    snapshot = graph.get_state(thread_config())
    values = snapshot.values
    if not values:
        request_form()
    else:
        st.caption(f"Request: *{values.get('request')}*")
        if snapshot.interrupts:
            pause = snapshot.interrupts[0].value
            if pause["type"] == "clarify":
                clarify_form(pause, len(values.get("qa_log", [])))
            else:
                plan_form(pause["plan"])
        elif values.get("brief"):
            show_brief(values["brief"])
            if values.get("postings") and values.get("data_mode") != "simulated":
                accuracy_check(values)
        elif snapshot.next:  # stopped mid-run (error or browser refresh): resume from checkpoint
            st.warning("This run stopped before finishing. Its progress is saved in the checkpoint.")
            if st.button("🔁 Retry last step", type="primary"):
                run_graph(None)


# ------------------------------------------------------------- monitor tab
with tab_monitor:
    st.subheader("API usage today (internal counters)")
    st.caption("These are this app's own counters and budgets - NOT official provider quotas. Check official "
               "remaining quota in Google AI Studio, the Groq console and the Adzuna developer dashboard.")
    df = pd.DataFrame(storage.usage_summary())
    df["model / endpoint"] = df["provider"].map({"gemini": config.GEMINI_MODEL, "groq": config.GROQ_MODEL,
                                                "adzuna": "Adzuna search API", "jooble": "Jooble API"})
    df["configured"] = df["provider"].map({
        "gemini": bool(config.GOOGLE_API_KEY), "groq": bool(config.GROQ_API_KEY),
        "adzuna": bool(config.ADZUNA_APP_ID and config.ADZUNA_APP_KEY), "jooble": bool(config.JOOBLE_API_KEY)})
    st.dataframe(df, use_container_width=True, hide_index=True)
    reserve = f"{config.EVAL_RESERVE_PCT}% budget reserve " + (
        "held back (live mode)" if config.MODE == "live" else "available (demo mode)")
    st.caption(f"Live runs today: {storage.count_today('app', 'run')}/{config.MAX_RUNS_PER_DAY} · {reserve} · "
               f"job-data cache TTL: {config.CACHE_TTL_HOURS} h")
    st.subheader("Recent events")
    st.dataframe(pd.DataFrame(storage.recent_events(40)), use_container_width=True, hide_index=True)


# --------------------------------------------------------------- about tab
with tab_about:
    st.subheader("Agent graph (generated from the compiled LangGraph)")
    g = graph.get_graph()
    dot = ["digraph { rankdir=TB; node [shape=box, style=rounded, fontname=Helvetica];"]
    for e in g.edges:
        style = ' [style=dashed, color="#4F46E5"]' if e.conditional else ""
        dot.append(f'"{e.source}" -> "{e.target}"{style};')
    st.graphviz_chart("\n".join(dot) + "}")
    st.caption("Dashed arrows = conditional routing decisions (clarify or skip, enough postings or broaden, "
               "fan-out to parallel batches).")
    st.markdown("""
**How a run works**
1. **Intake** - the LLM extracts role, location, seniority and currency into a Pydantic model.
2. **Clarify** - if the request is ambiguous the graph *pauses* with `interrupt()` and asks 1-3 questions;
   your answers resume the same thread with `Command(resume=...)`.
3. **Plan + review** - the LLM drafts title variants and filters; you can edit/approve (second pause).
4. **Fetch** - the LLM calls the `search_jobs` tool (Adzuna, Jooble fallback); postings are filtered and de-duplicated.
   Too few results? The search is broadened and retried, at most twice.
5. **Analyse** - Python computes all numbers; skills are extracted by the LLM in parallel batches (`Send` API).
6. **Brief** - the LLM writes the summary, insights, recommendations and outlook as structured output;
   confidence tags are capped by evidence counts.
""")
