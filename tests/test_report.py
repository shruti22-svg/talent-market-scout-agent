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
