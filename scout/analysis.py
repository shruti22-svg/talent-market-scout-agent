"""Deterministic Python analysis. Every number in the brief is computed here from the
real postings - the LLM never invents statistics.

Contents: text sanitising, deduplication, relevance filter, salary parsing and
normalisation, demand / compensation stats, skill normalisation, confidence rules."""
import re
import statistics
from collections import Counter
from datetime import datetime, timezone

# ---------------------------------------------------------------- sanitising
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_TAGS = re.compile(r"<[^>]+>")


def clean_text(text, limit: int = 600) -> str:
    """Job descriptions are untrusted: strip HTML/control chars and truncate."""
    text = _TAGS.sub(" ", str(text or ""))
    text = _CTRL.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()[:limit]


# ------------------------------------------------------------- deduplication
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def dedupe(postings: list[dict]) -> list[dict]:
    """Remove duplicates: same provider id, or same title + company + location
    (the same job is often returned for several title variants or re-posted)."""
    seen_ids, seen_keys, out = set(), set(), []
    for p in postings:
        key = (_norm(p["title"]), _norm(p.get("company")), _norm(p.get("location")))
        if p["id"] in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p["id"])
        seen_keys.add(key)
        out.append(p)
    return out


_STOP = {"senior", "junior", "lead", "principal", "staff", "sr", "jr", "i", "ii", "iii", "of", "and", "the", "a", "for"}


def is_relevant(title: str, search_titles: list[str]) -> bool:
    """Keep a posting only if ALL meaningful words of at least one searched title appear in it
    ("Senior Data Analyst" matches "Data Analyst"; "Civil Engineer" does not match "Software Engineer").
    Spacing variants are tolerated: "Backend Developer" matches "Back End Developer"."""
    words = set(_norm(title).split())
    compact = _norm(title).replace(" ", "")
    for t in search_titles:
        key_words = [w for w in _norm(t).split() if w not in _STOP]
        if key_words and (set(key_words) <= words or "".join(key_words) in compact):
            return True
    return False


# -------------------------------------------------------------------- salary
# Approximate reference FX rates to USD (only used when postings must be converted to
# a different currency). Clearly reported as approximate in the brief.
FX_TO_USD = {
    "USD": 1.0, "GBP": 1.27, "EUR": 1.08, "INR": 0.012, "AUD": 0.66, "CAD": 0.73,
    "SGD": 0.74, "NZD": 0.60, "ZAR": 0.055, "BRL": 0.18, "MXN": 0.055, "PLN": 0.25, "CHF": 1.13, "AED": 0.27,
}
COUNTRY_CURRENCY = {
    "gb": "GBP", "us": "USD", "in": "INR", "au": "AUD", "ca": "CAD", "sg": "SGD", "nz": "NZD",
    "za": "ZAR", "br": "BRL", "mx": "MXN", "pl": "PLN", "ch": "CHF", "at": "EUR", "be": "EUR",
    "de": "EUR", "es": "EUR", "fr": "EUR", "it": "EUR", "nl": "EUR", "ie": "EUR", "ae": "AED",
}
PERIOD_TO_YEAR = {"year": 1, "month": 12, "week": 52, "day": 260, "hour": 2080}


# (hourly-below, daily-below, monthly-below) cut-offs in local currency. A full-time ANNUAL
# salary below the monthly cut-off is implausible, so such a figure is read as a shorter period.
# India: day rates are rare, monthly pay is common -> no daily band.
_PERIOD_CUTOFFS = {"INR": (1_000, 1_000, 100_000)}


def guess_period(value: float, currency: str) -> str:
    """When the provider does not say the pay period, infer it from magnitude.
    Default cut-offs (USD-equivalent): < $200 hourly, < $2k daily (contractor day rate),
    < $10k monthly, otherwise yearly."""
    rate = FX_TO_USD.get(currency, 1.0)
    hourly, daily, monthly = _PERIOD_CUTOFFS.get(currency, (200 / rate, 2_000 / rate, 10_000 / rate))
    if value < hourly:
        return "hour"
    if value < daily:
        return "day"
    if value < monthly:
        return "month"
    return "year"


def parse_salary_text(text: str, default_currency: str = None):
    """Parse free-text salaries such as '$25 - $30 per hour', '₹6-9 LPA', '£40k a year'.
    Returns (min, max, currency or None, period or None) or None."""
    if not text:
        return None
    t = text.lower().replace(",", "")

    def has(pattern):  # whole-word match, so 'rs' does not match 'hours'
        return re.search(rf"(?<![a-z])(?:{pattern})(?![a-z])", t)

    currency = None
    for sym, cur in [("₹", "INR"), ("£", "GBP"), ("€", "EUR")]:
        if sym in t:
            currency = cur
            break
    if currency is None and "$" in t:  # '$' is the local dollar in CA/AU/SG/NZ, else USD
        currency = default_currency if default_currency in {"USD", "CAD", "AUD", "SGD", "NZD"} else "USD"
    if currency is None:
        for word, cur in [("inr|rs|lpa|lakhs?|lacs?", "INR"), ("gbp", "GBP"), ("eur", "EUR"), ("usd", "USD"),
                          ("aed", "AED")]:
            if has(word):
                currency = cur
                break

    # Numbers with optional multiplier; percentages (bonus %) are ignored.
    items = []
    for num, suffix in re.findall(r"(\d+(?:\.\d+)?)\s*(%|k\b|lpa|lakhs?|lacs?|l\b|cr\b)?", t):
        if suffix == "%":
            continue
        mult = {"k": 1_000, "cr": 10_000_000}.get(suffix, 100_000 if suffix else 1)
        items.append((float(num), mult))
    if not items:
        return None
    # A multiplier on the last number applies to bare numbers before it: '40-50k' -> 40k-50k.
    shared = next((m for _, m in reversed(items) if m > 1), 1)
    values = [v * (m if m > 1 else shared) for v, m in items]
    values = [v for v in values if v > 0 and v >= max(values) / 20]  # drop stray small numbers
    if not values:
        return None
    period = None
    for pattern, p in [("hour|hourly|hr", "hour"), ("day|daily", "day"), ("week|weekly", "week"),
                       ("month|monthly|mo|pm", "month"), ("year|yearly|annum|annual|yr|lpa|pa", "year")]:
        if has(pattern):
            period = p
            break
    return min(values[:2]), max(values[:2]), currency, period


def annual_salary(p: dict, target_currency: str):
    """Midpoint of a posting's salary, converted to a yearly figure in target currency.
    Returns None when salary is missing or only estimated by the provider."""
    if p.get("salary_predicted"):
        return None
    lo, hi = p.get("salary_min"), p.get("salary_max")
    if not lo and not hi:
        return None
    lo, hi = lo or hi, hi or lo
    currency = p.get("salary_currency") or target_currency
    mid = (lo + hi) / 2
    period = p.get("salary_period") or guess_period(mid, currency)
    yearly = mid * PERIOD_TO_YEAR.get(period, 1)
    if currency != target_currency:
        if currency not in FX_TO_USD or target_currency not in FX_TO_USD:
            return None
        yearly = yearly * FX_TO_USD[currency] / FX_TO_USD[target_currency]
    # Discard implausible values (< $1k or > $2M per year) as data errors.
    usd = yearly * FX_TO_USD.get(target_currency, 1.0)
    if usd < 1_000 or usd > 2_000_000:
        return None
    return yearly


MIN_SALARY_SAMPLE = 10  # same cut-off as Medium confidence: below this, a few jobs decide the median


def salary_is_reliable(salary: dict) -> bool:
    """Only show a median or suggest a pay band when enough postings disclose pay."""
    return salary["disclosed_count"] >= MIN_SALARY_SAMPLE


def thin_salary_note(salary: dict) -> str:
    n = salary["disclosed_count"]
    return (f"Only {n} of {salary['total_postings']} postings disclose{'s' if n == 1 else ''} pay. "
            f"At least {MIN_SALARY_SAMPLE} are needed for a reliable median.")


def salary_stats(postings: list[dict], currency: str) -> dict:
    values = sorted(v for v in (annual_salary(p, currency) for p in postings) if v is not None)
    n, total = len(values), len(postings)
    stats = {
        "currency": currency, "period": "year", "disclosed_count": n, "total_postings": total,
        "disclosure_pct": round(100 * n / total, 1) if total else 0.0,
        "median": None, "p25": None, "p75": None, "min": None, "max": None,
        "currencies_seen": sorted({p.get("salary_currency") for p in postings
                                   if p.get("salary_currency") and not p.get("salary_predicted")}),
    }
    if n:
        stats.update(median=round(statistics.median(values)), min=round(values[0]), max=round(values[-1]))
    if n >= 2:
        q = statistics.quantiles(values, n=4, method="inclusive")
        stats.update(p25=round(q[0]), p75=round(q[2]))
    elif n == 1:
        stats.update(p25=round(values[0]), p75=round(values[0]))
    return stats


# ------------------------------------------------------------ demand & volume
def _age_days(created):
    try:
        dt = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max((datetime.now(timezone.utc) - dt).days, 0)
    except (ValueError, TypeError):
        return None


def demand_stats(postings: list[dict], total_reported: int) -> dict:
    ages = [a for a in (_age_days(p.get("created")) for p in postings) if a is not None]
    companies = Counter()
    display = {}
    for p in postings:
        name = (p.get("company") or "Unknown").strip()
        key = _norm(name)
        if not key or key in {"unknown", "confidential", "company confidential"}:
            continue
        companies[key] += 1
        display.setdefault(key, name)
    return {
        "postings_analysed": len(postings),
        "total_reported_by_api": total_reported,
        "posted_last_7_days": sum(a <= 7 for a in ages),
        "posted_last_30_days": sum(a <= 30 for a in ages),
        "median_age_days": statistics.median(ages) if ages else None,
        "distinct_employers": len(companies),
        "top_employers": [{"name": display[k], "postings": c} for k, c in companies.most_common(10)],
        "by_source": dict(Counter(p["source"] for p in postings)),
    }


# --------------------------------------------------------------------- skills
# canonical display name -> spelling variants that should be merged into it
SKILL_SYNONYMS = {
    "SQL": ["sql", "sql queries", "structured query language", "t-sql", "tsql"],
    "PostgreSQL": ["postgres", "postgresql", "postgre sql", "psql"],
    "MySQL": ["mysql", "my sql"],
    "Python": ["python", "python3", "python 3", "python programming"],
    "R": ["r", "r programming", "r language"],
    "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Power BI": ["power bi", "powerbi", "power-bi", "microsoft power bi"],
    "Tableau": ["tableau"],
    "Looker": ["looker", "looker studio"],
    "JavaScript": ["javascript", "js", "java script"],
    "TypeScript": ["typescript", "ts"],
    "Java": ["java"],
    "C#": ["c#", "csharp", "c sharp"],
    "C++": ["c++", "cpp"],
    "Go": ["go", "golang"],
    ".NET": [".net", "net", "dotnet", "dot net", "asp.net"],
    "React": ["react", "react.js", "reactjs"],
    "Node.js": ["node", "node.js", "nodejs"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "CI/CD": ["ci/cd", "cicd", "ci cd", "continuous integration"],
    "Git": ["git", "github", "gitlab"],
    "Machine Learning": ["machine learning", "ml"],
    "Full-Stack Development": ["full stack", "full-stack", "full stack development", "full-stack development"],
    "Deep Learning": ["deep learning", "dl"],
    "NLP": ["nlp", "natural language processing"],
    "Statistics": ["statistics", "statistical analysis"],
    "Data Visualization": ["data visualization", "data visualisation", "visualization", "dashboards"],
    "ETL": ["etl", "elt", "data pipelines"],
    "Spark": ["spark", "apache spark", "pyspark"],
    "Snowflake": ["snowflake"],
    "Communication": ["communication", "communication skills", "verbal communication", "written communication"],
    "Stakeholder Management": ["stakeholder management", "stakeholder communication"],
    "Agile": ["agile", "scrum", "agile methodologies"],
    "AutoCAD": ["autocad", "auto cad"],
    "SolidWorks": ["solidworks", "solid works"],
    "Project Management": ["project management", "pmp"],
    "Linux": ["linux", "unix"],
    "REST APIs": ["rest", "rest api", "rest apis", "restful apis", "apis"],
}
_VARIANT_TO_CANON = {v: canon for canon, vs in SKILL_SYNONYMS.items() for v in vs}


def normalize_skill(raw: str):
    """'Postgres ' -> 'PostgreSQL'; 'Communication skills' -> 'Communication'.
    Unknown skills are kept with tidy casing. Returns None for empty/noise."""
    s = re.sub(r"\s+", " ", str(raw or "").strip(" ,;:()[]").rstrip(".").lower())
    s = re.sub(r"\b(skills?|knowledge of|experience (with|in)|proficiency in)\b", "", s).strip()
    if not s or len(s) > 40:
        return None
    if s in _VARIANT_TO_CANON:
        return _VARIANT_TO_CANON[s]
    return s.title() if s.islower() and len(s) > 3 else s.upper() if len(s) <= 3 else s


# Everyday words that are also skill names ("excel in", "rest of", "on the go", "net salary").
_AMBIGUOUS_WORDS = {"excel", "rest", "net", "go", "apis", "node", "spark", "ts", "visualization", "dashboards"}


def keyword_skills(text: str) -> list[str]:
    """Fallback skill extraction (used only if every LLM fails for a batch):
    match known skill spellings with word boundaries."""
    t = " " + (text or "").lower() + " "
    found = set()
    for variant, canon in _VARIANT_TO_CANON.items():
        if variant in _AMBIGUOUS_WORDS or (len(variant) <= 2 and variant not in {"r", "ml", "js"}):
            continue
        if len(variant) <= 2:  # very short words need strict matching, e.g. " R " or "R,"
            if re.search(rf"[\s,(/]{re.escape(variant)}[\s,)/.]", t):
                found.add(canon)
        elif re.search(rf"(?<![a-z0-9]){re.escape(variant)}(?![a-z0-9])", t):
            found.add(canon)
    return sorted(found)


def count_skills(skills_by_posting: dict[str, list[str]], total: int, top_n: int = 15) -> list[dict]:
    """Count each normalised skill at most ONCE per posting."""
    counter = Counter()
    for skills in skills_by_posting.values():
        counter.update({s for s in (normalize_skill(x) for x in skills) if s})
    return [
        {"skill": s, "postings": c, "pct": round(100 * c / total, 1) if total else 0.0}
        for s, c in counter.most_common(top_n)
    ]


# ----------------------------------------------------------------- confidence
def confidence_for(evidence_count: int, postings_analysed: int) -> str:
    """Evidence thresholds (justified in README):
    High   >= 30 supporting postings AND >= 50 analysed  (strong, consistent evidence)
    Medium >= 10 supporting postings                    (partial evidence, share with caveat)
    Low    otherwise                                    (thin, directional only)"""
    if evidence_count >= 30 and postings_analysed >= 50:
        return "High"
    if evidence_count >= 10:
        return "Medium"
    return "Low"


_RANK = {"Low": 0, "Medium": 1, "High": 2}


def cap_confidence(llm_value: str, evidence_count: int, postings_analysed: int) -> str:
    """The LLM may be more cautious than the rule, never more confident."""
    rule = confidence_for(evidence_count, postings_analysed)
    return llm_value if _RANK.get(llm_value, 0) <= _RANK[rule] else rule
