"""Unit tests for the deterministic analysis (every number in the brief comes from here)."""
from scout.analysis import (annual_salary, cap_confidence, clean_text, confidence_for, count_skills, dedupe,
                            demand_stats, guess_period, is_relevant, keyword_skills, normalize_skill,
                            parse_salary_text, salary_is_reliable, salary_stats, thin_salary_note)


def P(i, title="Data Analyst", company="Acme", location="Bangalore", **kw):
    base = {"id": str(i), "source": "test", "title": title, "company": company, "location": location,
            "created": None, "salary_min": None, "salary_max": None, "salary_currency": None,
            "salary_period": None, "salary_predicted": False, "description": ""}
    return {**base, **kw}


def test_dedupe_by_id_and_by_title_company_location():
    rows = [P(1), P(1), P(2, title="data analyst ", company="ACME"), P(3, company="Other")]
    out = dedupe(rows)
    assert [p["id"] for p in out] == ["1", "3"]


def test_relevance_filter_ignores_seniority_words():
    assert is_relevant("Senior Data Analyst", ["Data Analyst"])
    assert not is_relevant("Senior Chef", ["Senior Data Analyst"])
    assert not is_relevant("Civil Engineer", ["Software Engineer"])
    assert not is_relevant("Data Entry Clerk", ["Data Analyst"])
    assert is_relevant("Backend Developer", ["Back End Developer"])


def test_parse_salary_text_formats():
    assert parse_salary_text("$25 - $30 per hour") == (25, 30, "USD", "hour")
    assert parse_salary_text("£40k a year") == (40000, 40000, "GBP", "year")
    lo, hi, cur, period = parse_salary_text("6-9 LPA")
    assert (lo, hi, cur, period) == (600000, 900000, "INR", "year")
    assert parse_salary_text("£40-50k a year")[:2] == (40000, 50000)
    assert parse_salary_text("₹6-9 Lakhs per annum")[:2] == (600000, 900000)
    assert parse_salary_text("Up to £45,000 per annum + 10% bonus")[:2] == (45000, 45000)
    assert parse_salary_text("$60,000 a year", default_currency="CAD")[2] == "CAD"
    assert parse_salary_text("") is None
    assert parse_salary_text("competitive") is None


def test_guess_period_per_currency():
    assert guess_period(1_100_000, "INR") == "year"     # 11 LPA is annual, not monthly
    assert guess_period(50_000, "INR") == "month"
    assert guess_period(25, "USD") == "hour"
    assert guess_period(500, "GBP") == "day"            # contractor day rate
    assert guess_period(5_000, "USD") == "month"
    assert guess_period(85_000, "USD") == "year"


def test_annual_salary_normalisation_and_exclusions():
    assert annual_salary(P(1, salary_min=20, salary_max=30, salary_currency="USD"), "USD") == 25 * 2080
    assert annual_salary(P(1, salary_min=5000, salary_max=5000, salary_currency="USD", salary_period="month"),
                         "USD") == 60000
    assert annual_salary(P(1, salary_min=90000, salary_max=90000, salary_predicted=True), "USD") is None
    assert annual_salary(P(1), "USD") is None
    # currency conversion GBP -> USD uses the reference table
    assert round(annual_salary(P(1, salary_min=100000, salary_max=100000, salary_currency="GBP"), "USD")) == 127000


def test_salary_stats_median_middle_50_and_disclosure():
    rows = [P(i, salary_min=v, salary_max=v, salary_currency="USD", salary_period="year")
            for i, v in enumerate([40000, 50000, 60000, 70000, 80000])] + [P(9), P(10)]
    s = salary_stats(rows, "USD")
    assert s["median"] == 60000 and s["p25"] == 50000 and s["p75"] == 70000
    assert s["disclosed_count"] == 5 and s["disclosure_pct"] == round(100 * 5 / 7, 1)


def test_salary_stats_no_data():
    s = salary_stats([P(1)], "INR")
    assert s["median"] is None and s["disclosure_pct"] == 0.0


def test_demand_stats_top_employers_and_recency():
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    rows = [P(1, company="Acme", created=now.isoformat()), P(2, company="acme", created=(now - timedelta(days=20)).isoformat()),
            P(3, company="Unknown"), P(4, company="Beta")]
    d = demand_stats(rows, 500)
    assert d["top_employers"][0] == {"name": "Acme", "postings": 2}
    assert d["posted_last_7_days"] == 1 and d["posted_last_30_days"] == 2
    assert d["distinct_employers"] == 2 and d["total_reported_by_api"] == 500


def test_skill_normalisation_merges_variants():
    assert normalize_skill("Postgres") == normalize_skill("PostgreSQL ") == "PostgreSQL"
    assert normalize_skill("Communication skills") == "Communication"
    assert normalize_skill("power-bi") == "Power BI"
    assert normalize_skill(".NET") == normalize_skill("NET") == ".NET"
    assert normalize_skill("Node.js.") == "Node.js"
    assert normalize_skill("") is None


def test_skills_counted_once_per_posting():
    counts = count_skills({"a": ["SQL", "sql", "Postgres", "PostgreSQL"], "b": ["SQL"]}, total=2)
    as_dict = {c["skill"]: c["postings"] for c in counts}
    assert as_dict == {"SQL": 2, "PostgreSQL": 1}
    assert counts[0]["pct"] == 100.0


def test_keyword_skill_fallback():
    found = keyword_skills("Need SQL, Python and PowerBI; R is a plus.")
    assert {"SQL", "Python", "Power BI", "R"} <= set(found)
    # everyday words are not skills
    assert keyword_skills("You will excel in the rest of the team on the go; net salary") == []


def test_confidence_rules_and_cap():
    assert confidence_for(40, 100) == "High"
    assert confidence_for(40, 45) == "Medium"   # small sample caps at Medium
    assert confidence_for(12, 100) == "Medium"
    assert confidence_for(3, 100) == "Low"
    assert cap_confidence("High", 5, 100) == "Low"      # LLM can't overstate
    assert cap_confidence("Low", 80, 100) == "Low"      # but may be more cautious


def test_clean_text_strips_html_and_truncates():
    assert clean_text("<b>Hi</b>\x00 there", 100) == "Hi there"
    assert len(clean_text("x" * 1000)) == 600


def test_median_needs_ten_disclosed_salaries():
    def stats(n):
        paid = [P(i, salary_min=50000, salary_max=50000, salary_currency="USD", salary_period="year") for i in range(n)]
        return salary_stats(paid + [P(99)], "USD")
    assert not salary_is_reliable(stats(9)) and salary_is_reliable(stats(10))
    assert "Only 4 of 5 postings disclose pay" in thin_salary_note(stats(4))
