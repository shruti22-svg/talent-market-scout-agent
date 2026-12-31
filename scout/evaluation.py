"""Measures how correctly the AI reads skills, against answers labelled by a human.

  1. labelling_sheet(...)  -> CSV of sampled postings with an EMPTY `correct_skills` column
  2. a human fills it in, WITHOUT seeing the AI's answers (so the labels are not biased)
  3. score(...)            -> precision, recall and F1 for the AI, and for the keyword baseline

Precision = of the skills the AI listed, how many were right.
Recall    = of the skills really in the posting, how many the AI found."""
import csv
import io
import random
import re

from scout.analysis import keyword_skills, normalize_skill

TEXT_LIMIT = 400  # the AI reads this many characters of each description (used by graph.route_to_batches)
COLUMNS = ["posting_id", "title", "description", "correct_skills"]


def _skill_set(skills) -> set[str]:
    return {s for s in (normalize_skill(x) for x in skills) if s}


def sample_postings(postings: list[dict], size: int = 50, seed: int = 42) -> list[dict]:
    """Random but repeatable sample, so the first (newest) postings are not favoured."""
    return random.Random(seed).sample(postings, min(size, len(postings)))


def labelling_sheet(postings: list[dict]) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(COLUMNS)
    for p in postings:  # exactly the text the AI saw, otherwise recall would be unfair
        writer.writerow([p["id"], p["title"], p["description"][:TEXT_LIMIT], ""])
    return out.getvalue()


def ai_answers(postings: list[dict], batch_results: list[dict]) -> dict[str, list[str]]:
    found = {}
    for r in batch_results:
        found.update(r["skills"])
    return {p["id"]: sorted(_skill_set(found.get(p["id"], []))) for p in postings}


def read_labels(data: bytes) -> list[dict]:
    """Rows a human has labelled. An empty cell means 'not labelled yet' and is skipped;
    the word 'none' means 'I checked, this posting names no skills'."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:  # Excel on Windows may save in this encoding
        text = data.decode("cp1252", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not set(COLUMNS) <= set(reader.fieldnames or []):
        raise ValueError("This is not the labelling sheet: it needs the columns " + ", ".join(COLUMNS))
    rows = []
    for r in reader:
        cell = (r["correct_skills"] or "").strip()
        if cell:
            skills = [] if cell.lower() == "none" else re.split(r"[;,\n]", cell)
            rows.append({**r, "correct": _skill_set(skills)})
    return rows


def _metrics(pairs: list[tuple[set, set]]) -> dict:
    right = sum(len(found & correct) for found, correct in pairs)
    extra = sum(len(found - correct) for found, correct in pairs)
    missed = sum(len(correct - found) for found, correct in pairs)
    precision = right / (right + extra) if right + extra else None
    recall = right / (right + missed) if right + missed else None
    f1 = 2 * right / (2 * right + extra + missed) if right + extra + missed else None
    pct = {k: None if v is None else round(100 * v, 1)
           for k, v in (("precision", precision), ("recall", recall), ("f1", f1))}
    return {**pct, "right": right, "extra": extra, "missed": missed}


def score(labels: list[dict], answers: dict[str, list[str]]) -> dict:
    rows = [r for r in labels if r["posting_id"] in answers]
    if not rows:
        raise ValueError("No labelled postings match the AI answers. Use the two files from the same run.")
    ai = [(_skill_set(answers[r["posting_id"]]), r["correct"]) for r in rows]
    baseline = [(set(keyword_skills(r["title"] + " " + r["description"])), r["correct"]) for r in rows]
    mistakes = [{"posting_id": r["posting_id"], "title": r["title"], "extra (not in posting)": ", ".join(sorted(f - c)),
                 "missed": ", ".join(sorted(c - f))} for r, (f, c) in zip(rows, ai) if f != c]
    return {"postings_scored": len(rows), "ai": _metrics(ai), "keyword_baseline": _metrics(baseline),
            "mistakes": mistakes}
