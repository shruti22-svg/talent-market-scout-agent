"""Accuracy check: the scoring maths, the labelling rules and file handling."""
import pytest

from scout import evaluation as ev


def _posting(i, description="Need SQL and Python"):
    return {"id": f"p{i}", "title": "Data Analyst", "description": description}


def _sheet(*cells):
    lines = ["posting_id,title,description,correct_skills"]
    lines += [f'p{i},Data Analyst,Need SQL and Python,"{c}"' for i, c in enumerate(cells)]
    return "\n".join(lines).encode()


def test_precision_recall_and_f1():
    labels = ev.read_labels(_sheet("SQL, Python, Excel", "SQL"))
    r = ev.score(labels, {"p0": ["SQL", "Python"], "p1": ["SQL", "Tableau"]})
    assert (r["ai"]["right"], r["ai"]["extra"], r["ai"]["missed"]) == (3, 1, 1)
    assert r["ai"]["precision"] == r["ai"]["recall"] == r["ai"]["f1"] == 75.0
    assert r["keyword_baseline"]["right"] == 3 and len(r["mistakes"]) == 2


def test_spelling_variants_match():
    r = ev.score(ev.read_labels(_sheet("postgres; ms excel")), {"p0": ["PostgreSQL", "Excel"]})
    assert r["ai"]["f1"] == 100.0 and r["mistakes"] == []


def test_empty_cell_is_skipped_but_none_is_scored():
    labels = ev.read_labels(_sheet("", "none"))
    assert [r["posting_id"] for r in labels] == ["p1"]
    r = ev.score(labels, {"p0": ["SQL"], "p1": ["SQL"]})
    assert r["postings_scored"] == 1 and r["ai"]["precision"] == 0.0 and r["ai"]["recall"] is None


def test_wrong_files_give_clear_errors():
    with pytest.raises(ValueError, match="labelling sheet"):
        ev.read_labels(b"a,b\n1,2")
    with pytest.raises(ValueError, match="same run"):
        ev.score(ev.read_labels(_sheet("SQL")), {"other": ["SQL"]})


def test_sheet_hides_ai_answers_and_shows_only_what_the_ai_read():
    posts = [_posting(i, "x" * 600) for i in range(80)]
    sample = ev.sample_postings(posts)
    assert len(sample) == 50 and sample == ev.sample_postings(posts)
    sheet = ev.labelling_sheet(sample)
    assert "x" * 400 in sheet and "x" * 401 not in sheet
    assert ev.read_labels(sheet.encode("utf-8-sig")) == []
    answers = ev.ai_answers(sample[:1], [{"skills": {sample[0]["id"]: ["sql", "SQL"]}}])
    assert answers == {sample[0]["id"]: ["SQL"]}
