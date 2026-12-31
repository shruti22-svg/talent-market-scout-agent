"""Report generation tests: JSON is valid/serialisable and Markdown has every required section."""
import json

from scout.report import to_markdown
from tests.conftest import run_to_end


def test_reports_contain_required_sections(graph):
    out, _ = run_to_end(graph, "Engineer, Texas", answers=["Software engineer", "Austin"])
    b = out["brief"]
    json.dumps(b)  # JSON report must serialise
    md = to_markdown(b)
    for section in ["## Summary", "## Hiring outlook", "## Insights", "## Recommendations", "## Demand & volume",
                    "## Compensation", "## Most requested skills", "### Questions asked", "### Assumptions",
                    "### Data sources", "### Execution notes", "SIMULATED DATA"]:
        assert section in md
    assert "Software engineer" in md and "Austin" in md


def test_zero_postings_report(graph):
    out, _ = run_to_end(graph, "nichexyz specialist, Bangalore")
    md = to_markdown(out["brief"])
    assert "Insufficient data" in md and "Postings analysed: 0" in md


def test_thin_salary_data_hides_median_and_pay_band():
    from scout.graph import write_brief
    from scout.analysis import demand_stats, salary_stats
    posts = [{"id": str(i), "source": "adzuna", "title": "Data Analyst", "company": f"C{i}", "created": None,
              "salary_min": 987654 if i < 4 else None, "salary_max": None, "salary_currency": "INR",
              "salary_period": "year"} for i in range(75)]
    stats = {"demand": demand_stats(posts, 74), "salary": salary_stats(posts, "INR"), "top_skills": []}
    b = write_brief({"request": "Data Analyst, Bangalore", "role": "Data Analyst", "location": "Bangalore",
                     "data_mode": "simulated", "stats": stats}, {}, store=None)["brief"]
    assert b["recommendations"]["salary_band"].startswith("Insufficient data")
    assert next(i for i in b["insights"] if i["dimension"] == "compensation")["evidence_count"] == 4
    md = to_markdown(b)
    assert "987,654" not in md and "Median not shown" in md and "for one job title: 74" in md
