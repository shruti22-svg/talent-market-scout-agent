"""Job data providers: Adzuna (primary) and Jooble (secondary, optional key),
plus the simulated provider for mock mode.

Every provider's response is normalised into the same JobPosting shape, keeps its
`source`, and is cached by normalised search parameters."""
import hashlib
import time

import requests
from pydantic import ValidationError

from scout import config, storage
from scout.analysis import COUNTRY_CURRENCY, clean_text, parse_salary_text
from scout.mock_data import simulated_postings
from scout.schemas import JobPosting

ADZUNA_COUNTRIES = {"gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "in",
                    "it", "mx", "nl", "nz", "pl", "sg", "za"}
# Location words meaning "the whole country" -> search without a `where` filter.
_COUNTRY_WIDE = {"anywhere", "remote", "nationwide", "india", "united states", "usa", "us", "uk",
                 "united kingdom", "great britain", "australia", "canada", "germany", "france", "singapore"}
MAX_ATTEMPTS = 3        # bounded retries per HTTP call
BACKOFF_SECONDS = 1.0   # 1s, 2s, 4s ... (tests set this to 0)
TIMEOUT_SECONDS = 15


class ProviderError(Exception):
    """A jobs provider failed. `permanent` errors (bad key, bad request) are never retried."""

    def __init__(self, message: str, permanent: bool = False):
        super().__init__(message)
        self.permanent = permanent


def _http(provider: str, method: str, url: str, **kwargs) -> dict:
    """HTTP call with timeout, exponential backoff, Retry-After support and budget checks."""
    last_error = "unknown error"
    for attempt in range(MAX_ATTEMPTS):
        if not storage.has_budget(provider):
            raise ProviderError(f"{provider} internal daily request budget reached", permanent=True)
        start = time.time()
        try:
            resp = requests.request(method, url, timeout=TIMEOUT_SECONDS, **kwargs)
        except requests.RequestException as e:  # timeout, DNS, connection reset ...
            storage.log_event(provider, "request", ok=False, ms=(time.time() - start) * 1000, detail=type(e).__name__)
            last_error = f"network error ({type(e).__name__})"
            time.sleep(BACKOFF_SECONDS * 2 ** attempt)
            continue
        ms = (time.time() - start) * 1000
        storage.log_event(provider, "request", ok=resp.ok, ms=ms, detail=f"HTTP {resp.status_code}")
        if resp.status_code in (400, 401, 403, 404):
            raise ProviderError(f"{provider} rejected the request (HTTP {resp.status_code})", permanent=True)
        if resp.status_code == 429 or resp.status_code >= 500:
            last_error = f"HTTP {resp.status_code}"
            retry_after = resp.headers.get("Retry-After", "")
            wait = float(retry_after) if retry_after.isdigit() else BACKOFF_SECONDS * 2 ** attempt
            time.sleep(min(wait, 10))
            continue
        try:
            return resp.json()
        except ValueError:
            last_error = "malformed JSON response"
            time.sleep(BACKOFF_SECONDS * 2 ** attempt)
    raise ProviderError(f"{provider} failed after {MAX_ATTEMPTS} attempts: {last_error}")


def _num(value):
    """Messy numeric fields ('N/A', '', None) -> float or None."""
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _posting_id(source: str, raw_id, *parts) -> str:
    """Provider id, or a stable hash of title/company/url when the id is missing."""
    if raw_id not in (None, ""):
        return f"{source}-{raw_id}"
    return f"{source}-h" + hashlib.md5("|".join(str(p) for p in parts).encode()).hexdigest()[:12]


def _safe_posting(**fields):
    """Validate one record; return None (skip it) instead of crashing on bad data."""
    try:
        return JobPosting(**fields).model_dump()
    except ValidationError:
        return None


# ------------------------------------------------------------------- Adzuna
def fetch_adzuna(title: str, location: str, country_code: str, max_days_old: int, limit: int):
    url = f"https://api.adzuna.com/v1/api/jobs/{country_code}/search/{{page}}"
    currency = COUNTRY_CURRENCY.get(country_code)
    postings, total = [], 0
    for page in range(1, min((limit + 49) // 50, 5) + 1):
        params = {
            "app_id": config.ADZUNA_APP_ID, "app_key": config.ADZUNA_APP_KEY,
            "title_only": title, "results_per_page": 50, "max_days_old": max_days_old,
            "content-type": "application/json",
        }
        if location and location.strip().lower() not in _COUNTRY_WIDE | {country_code}:
            params["where"] = location
        data = _http("adzuna", "GET", url.format(page=page), params=params)
        results = data.get("results") if isinstance(data, dict) else None
        if not isinstance(results, list):
            raise ProviderError("adzuna returned an unexpected response shape")
        total = int(_num(data.get("count")) or 0)
        for r in results:
            if not isinstance(r, dict):
                continue
            lo, hi = _num(r.get("salary_min")), _num(r.get("salary_max"))
            job_title = clean_text(r.get("title"), 120) or "Untitled"
            company = clean_text((r.get("company") or {}).get("display_name"), 80) or "Unknown"
            posting = _safe_posting(
                id=_posting_id("adzuna", r.get("id"), job_title, company, r.get("redirect_url")), source="adzuna",
                title=job_title, company=company,
                location=clean_text((r.get("location") or {}).get("display_name"), 80),
                created=str(r["created"]) if r.get("created") else None,
                salary_min=lo, salary_max=hi, salary_currency=currency if (lo or hi) else None,
                salary_period=None,  # Adzuna usually annualises, but not always -> inferred later
                salary_predicted=str(r.get("salary_is_predicted")) == "1",
                description=clean_text(r.get("description")), url=str(r.get("redirect_url") or ""),
            )
            if posting:
                postings.append(posting)
        if len(results) < 50 or len(postings) >= limit:
            break
    return postings[:limit], total


# ------------------------------------------------------------------- Jooble
def fetch_jooble(title: str, location: str, country_code: str, max_days_old: int, limit: int):
    url = f"https://jooble.org/api/{config.JOOBLE_API_KEY}"
    since = time.strftime("%Y-%m-%d", time.gmtime(time.time() - max_days_old * 86400))
    postings, total = [], 0
    for page in range(1, min((limit + 19) // 20, 5) + 1):
        body = {"keywords": title, "location": location, "page": str(page), "datecreatedfrom": since}
        data = _http("jooble", "POST", url, json=body)
        jobs = data.get("jobs") if isinstance(data, dict) else None
        if jobs is None:
            jobs = []
        if not isinstance(jobs, list):
            raise ProviderError("jooble returned an unexpected response shape")
        total = int(_num(data.get("totalCount")) or 0)
        for r in jobs:
            if not isinstance(r, dict):
                continue
            parsed = parse_salary_text(str(r.get("salary") or ""), COUNTRY_CURRENCY.get(country_code))
            lo, hi, cur, period = parsed if parsed else (None, None, None, None)
            job_title = clean_text(r.get("title"), 120) or "Untitled"
            company = clean_text(r.get("company"), 80) or "Unknown"
            posting = _safe_posting(
                id=_posting_id("jooble", r.get("id"), job_title, company, r.get("link")), source="jooble",
                title=job_title, company=company, location=clean_text(r.get("location"), 80),
                created=str(r["updated"]) if r.get("updated") else None,
                salary_min=lo, salary_max=hi,
                salary_currency=(cur or COUNTRY_CURRENCY.get(country_code)) if lo else None,
                salary_period=period, salary_text=clean_text(r.get("salary"), 80),
                description=clean_text(r.get("snippet")), url=str(r.get("link") or ""),
            )
            if posting:
                postings.append(posting)
        if not jobs or len(postings) >= limit:
            break
    return postings[:limit], total


FETCHERS = {"adzuna": fetch_adzuna, "jooble": fetch_jooble}


def provider_order(country_code: str) -> list[str]:
    """Adzuna first when it covers the country; Jooble as fallback when a key is configured."""
    order = []
    if country_code in ADZUNA_COUNTRIES and config.ADZUNA_APP_ID and config.ADZUNA_APP_KEY:
        order.append("adzuna")
    if config.JOOBLE_API_KEY:
        order.append("jooble")
    return order


def search_postings(title: str, location: str, country_code: str, max_days_old: int = 30,
                    limit: int = 100, simulated: bool = False) -> dict:
    """Fetch postings for ONE title. Returns
    {postings, total_reported, provider, cached, retrieved_at, errors}."""
    country_code = (country_code or "").lower()
    max_days_old = max(1, min(int(max_days_old), 90))
    limit = max(1, min(int(limit), config.MAX_POSTINGS))

    if simulated or config.MODE == "mock":
        postings, total = simulated_postings(title, location, country_code, max_days_old, limit)
        return {"postings": postings, "total_reported": total, "provider": "simulated",
                "cached": False, "retrieved_at": storage._iso(time.time()), "errors": []}

    order = provider_order(country_code)
    if not order:
        raise ProviderError(
            f"No configured jobs provider covers country '{country_code}'. Adzuna supports: "
            f"{', '.join(sorted(ADZUNA_COUNTRIES))}. Add JOOBLE_API_KEY for wider coverage.", permanent=True)

    errors = []
    for i, provider in enumerate(order):
        key = storage.cache_key(provider, title=title, location=location, country=country_code,
                                days=max_days_old, limit=limit)
        hit = storage.cache_get(key)
        if hit:
            payload, retrieved_at = hit
            storage.log_event(provider, "cache_hit", detail=title)
            return {"postings": payload["postings"], "total_reported": payload["total"], "provider": provider,
                    "cached": True, "retrieved_at": retrieved_at, "errors": errors}
        storage.log_event(provider, "cache_miss", detail=title)
        try:
            postings, total = FETCHERS[provider](title, location, country_code, max_days_old, limit)
        except ProviderError as e:
            errors.append(f"{provider}: {e}")
            if i + 1 < len(order):
                storage.log_event(provider, "fallback", ok=False, detail=f"switching to {order[i + 1]}")
            continue
        retrieved_at = storage.cache_put(key, provider, {"postings": postings, "total": total})
        return {"postings": postings, "total_reported": total, "provider": provider,
                "cached": False, "retrieved_at": retrieved_at, "errors": errors}
    raise ProviderError("All jobs providers failed - " + "; ".join(errors))
