"""Report rendering: MarketBrief dict -> readable Markdown, plus a template brief used
when there is no data or no LLM is available (built only from computed numbers)."""
from scout.analysis import confidence_for, salary_is_reliable, thin_salary_note
from scout.schemas import BriefDraft, HiringOutlook, Insight, Recommendations


def _money(v, cur):
    return f"{v:,.0f} {cur}" if v is not None else "n/a"


def template_draft(role: str, stats: dict, location: str, label: str = "") -> BriefDraft:
    """Deterministic brief from statistics only (no invented content)."""
    d, s, sk = stats["demand"], stats["salary"], stats["top_skills"]
    n = d["postings_analysed"]
    if n == 0:
        return BriefDraft(
            summary=f"{label}No job postings were found for {role} in {location} even after broadening the "
                    "search, so no market statistics can be reported.",
            insights=[Insight(dimension="demand", finding="No matching postings found in the searched window.",
                              confidence="Low", evidence_count=0)],
            recommendations=Recommendations(job_title=role, salary_band="Insufficient data",
                                            top_skills=["Insufficient data"]),
            hiring_outlook=HiringOutlook(rating="Hard to fill",
                                         reason="No visible postings: niche role or wrong search terms; verify "
                                                "with a broader title or location (low confidence)."),
        )
    top = [x["skill"] for x in sk[:5]]
    band = f"{_money(s['p25'], s['currency'])} - {_money(s['p75'], s['currency'])} per year" \
        if salary_is_reliable(s) else "Insufficient data. " + thin_salary_note(s)
    employers = ", ".join(e["name"] for e in d["top_employers"][:3]) or "n/a"
    insights = [
        Insight(dimension="demand", finding=f"{n} postings analysed; {d['posted_last_7_days']} posted in the last "
                f"7 days. Top employers: {employers}.", confidence=confidence_for(n, n), evidence_count=n),
        Insight(dimension="compensation", finding=f"{s['disclosure_pct']}% of postings disclose pay; median "
                f"{_money(s['median'], s['currency'])} per year." if salary_is_reliable(s) else thin_salary_note(s),
                confidence=confidence_for(s["disclosed_count"], n), evidence_count=s["disclosed_count"]),
    ]
    if sk:
        insights.append(Insight(dimension="skills", finding=f"Most requested skills: {', '.join(top)}.",
                                confidence=confidence_for(sk[0]["postings"], n), evidence_count=sk[0]["postings"]))
    return BriefDraft(
        summary=f"{label}{n} postings for {role} in {location} were analysed. "
                f"Pay is disclosed in {s['disclosure_pct']}% of them.",
        insights=insights,
        recommendations=Recommendations(job_title=role, salary_band=band, top_skills=top or ["n/a"]),
        hiring_outlook=HiringOutlook(rating="Competitive",
                                     reason=f"{label}Generated without an LLM from posting volume only; review manually."),
    )


def to_markdown(b: dict) -> str:
    s = b["market_stats"]
    d, sal, skills = s["demand"], s["salary"], s["top_skills"]
    mode = "SIMULATED DATA - not real market information" if b["data_mode"] == "simulated" else "Live job data"
    lines = [
        f"# Talent Market Brief: {b['role']} - {b['location']}",
        f"*Generated {b['generated_at']} · {mode}*", "",
        f"> **Request:** {b['request']}", "",
        "## Summary", b["summary"], "",
    ]
    if b["hiring_outlook"]:
        lines += [f"## Hiring outlook: **{b['hiring_outlook']['rating']}** (confidence: {b['outlook_confidence']})",
                  b["hiring_outlook"]["reason"], ""]
    else:
        lines += ["## Hiring outlook: not available (job data could not be retrieved)", ""]
    lines += [
        "## Insights", "| Dimension | Finding | Confidence | Postings |", "|---|---|---|---|",
    ]
    lines += [f"| {i['dimension']} | {i['finding']} | {i['confidence']} | {i['evidence_count']} |" for i in b["insights"]]
    r = b["recommendations"]
    lines += ["", "## Recommendations", f"- **Job title:** {r['job_title']}", f"- **Salary band:** {r['salary_band']}",
              f"- **Lead the JD with:** {', '.join(r['top_skills'])}", "",
              "## Demand & volume",
              f"- Postings analysed (after dedupe): **{d['postings_analysed']}**",
              f"- Most matches the jobs API reported for one job title: {d['total_reported_by_api']} "
              "(the analysed postings combine several titles, so they can be higher)",
              f"- Posted in last 7 days: {d['posted_last_7_days']} · last 30 days: {d['posted_last_30_days']}",
              f"- Distinct employers: {d['distinct_employers']}", "",
              "| Top employers | Postings |", "|---|---|"]
    lines += [f"| {e['name']} | {e['postings']} |" for e in d["top_employers"]]
    lines += ["", f"## Compensation (yearly, {sal['currency']})",
              f"- Salary disclosed in **{sal['disclosed_count']} of {sal['total_postings']}** postings "
              f"({sal['disclosure_pct']}%); provider estimates excluded",
              *([f"- Median: {_money(sal['median'], sal['currency'])}",
                 f"- Middle 50%: {_money(sal['p25'], sal['currency'])} - {_money(sal['p75'], sal['currency'])}",
                 f"- Range: {_money(sal['min'], sal['currency'])} - {_money(sal['max'], sal['currency'])}"]
                if salary_is_reliable(sal) else [f"- Median not shown. {thin_salary_note(sal)}"]), "",
              "## Most requested skills (counted once per posting)", "| Skill | Postings | Share |", "|---|---|---|"]
    lines += [f"| {x['skill']} | {x['postings']} | {x['pct']}% |" for x in skills]
    rn = b["run_notes"]
    lines += ["", "## Run notes", "### Questions asked"]
    lines += [f"- **Q:** {qa['question']}  \n  **A:** {qa['answer']}" for qa in rn["questions_and_answers"]] \
        or ["- None - the request was clear."]
    lines += ["", f"### Postings analysed: {rn['postings_analysed']}", "", "### Assumptions"]
    lines += [f"- {a}" for a in rn["assumptions"]] or ["- None"]
    lines += ["", "### Data sources"]
    for src in b["data_sources"]:
        if src.get("provider") == "none":
            lines.append(f"- '{src['title']}': failed - {src.get('error')}")
        else:
            lines.append(f"- '{src['title']}': {src['provider']}, {src['returned']} returned, "
                         f"{'cached' if src['cached'] else 'fresh'}, retrieved {src['retrieved_at']}")
    lines += ["", "### Execution notes"] + [f"- {x}" for x in rn["execution_notes"]]
    return "\n".join(lines) + "\n"
