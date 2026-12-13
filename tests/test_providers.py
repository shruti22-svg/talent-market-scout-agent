"""Jobs-provider tests with a fake HTTP layer: normalisation, retries, Retry-After,
permanent errors, Adzuna -> Jooble fallback, caching, cache expiry and budgets."""
import pytest
import requests

from scout import config, jobs_api, storage
from scout.jobs_api import ProviderError, search_postings

ADZUNA_PAGE = {"count": 321, "results": [
    {"id": 1, "title": "Data Analyst", "company": {"display_name": "Acme"},
     "location": {"display_name": "Bangalore, Karnataka"}, "created": "2026-12-01T00:00:00Z",
     "salary_min": 600000, "salary_max": 900000, "salary_is_predicted": "0",
     "description": "<p>SQL and Power BI</p>", "redirect_url": "https://x"},
    {"id": 2, "title": "Data Analyst", "company": {"display_name": "Beta"}, "location": {"display_name": "Bangalore"},
     "created": "2026-12-02T00:00:00Z", "salary_min": 700000, "salary_max": 700000, "salary_is_predicted": "1",
     "description": "Excel"},
]}
JOOBLE_PAGE = {"totalCount": 1, "jobs": [
    {"id": 9, "title": "Data Analyst", "company": "Gamma", "location": "Dubai", "snippet": "SQL",
     "salary": "AED 8k per month", "updated": "2026-12-05T00:00:00", "link": "https://j"}]}


class FakeResp:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.ok = status < 400

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setattr(config, "MODE", "demo")
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "id")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "key")
    monkeypatch.setattr(config, "JOOBLE_API_KEY", "")


def fake_http(monkeypatch, responses):
    """Each call pops the next response (or raises it if it is an exception)."""
    calls = []

    def _request(method, url, **kw):
        calls.append(url)
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(requests, "request", _request)
    return calls


def test_adzuna_normalisation(live, monkeypatch):
    fake_http(monkeypatch, [FakeResp(200, ADZUNA_PAGE)])
    r = search_postings("Data Analyst", "Bangalore", "in", 30, 50)
    p1, p2 = r["postings"]
    assert r["provider"] == "adzuna" and r["total_reported"] == 321 and not r["cached"]
    assert p1["source"] == "adzuna" and p1["company"] == "Acme" and p1["salary_currency"] == "INR"
    assert p1["description"] == "SQL and Power BI"          # HTML stripped
    assert p2["salary_predicted"] is True                    # estimates flagged


def test_retry_after_then_success(live, monkeypatch):
    calls = fake_http(monkeypatch, [FakeResp(429, {}, {"Retry-After": "0"}), FakeResp(200, ADZUNA_PAGE)])
    r = search_postings("Data Analyst", "Bangalore", "in", 30, 50)
    assert len(calls) == 2 and len(r["postings"]) == 2


def test_timeouts_are_bounded(live, monkeypatch):
    calls = fake_http(monkeypatch, [requests.Timeout()] * 3)
    with pytest.raises(ProviderError, match="All jobs providers failed"):
        search_postings("Data Analyst", "Bangalore", "in", 30, 50)
    assert len(calls) == jobs_api.MAX_ATTEMPTS == 3


def test_auth_error_is_not_retried(live, monkeypatch):
    calls = fake_http(monkeypatch, [FakeResp(401, {})])
    with pytest.raises(ProviderError):
        search_postings("Data Analyst", "Bangalore", "in", 30, 50)
    assert len(calls) == 1


def test_malformed_json_is_retried(live, monkeypatch):
    calls = fake_http(monkeypatch, [FakeResp(200, ValueError("bad json")), FakeResp(200, ADZUNA_PAGE)])
    assert len(search_postings("Data Analyst", "Bangalore", "in", 30, 50)["postings"]) == 2
    assert len(calls) == 2


def test_adzuna_failure_falls_back_to_jooble(live, monkeypatch):
    monkeypatch.setattr(config, "JOOBLE_API_KEY", "jk")
    fake_http(monkeypatch, [FakeResp(500, {})] * 3 + [FakeResp(200, JOOBLE_PAGE)])
    r = search_postings("Data Analyst", "Bangalore", "in", 30, 20)
    assert r["provider"] == "jooble" and r["postings"][0]["source"] == "jooble"
    assert any("adzuna" in e for e in r["errors"])
    assert storage.count_today("adzuna", "fallback") == 1


def test_unsupported_country_uses_jooble_or_fails_honestly(live, monkeypatch):
    with pytest.raises(ProviderError, match="No configured jobs provider"):
        search_postings("Data Analyst", "Dubai", "ae", 30, 20)
    monkeypatch.setattr(config, "JOOBLE_API_KEY", "jk")
    fake_http(monkeypatch, [FakeResp(200, JOOBLE_PAGE)])
    r = search_postings("Data Analyst", "Dubai", "ae", 30, 20)
    assert r["provider"] == "jooble"
    assert r["postings"][0]["salary_period"] == "month" and r["postings"][0]["salary_min"] == 8000


def test_cache_hit_avoids_second_request_and_expiry(live, monkeypatch):
    calls = fake_http(monkeypatch, [FakeResp(200, ADZUNA_PAGE), FakeResp(200, ADZUNA_PAGE)])
    search_postings("Data Analyst", "Bangalore", "in", 30, 50)
    again = search_postings("  data analyst", "BANGALORE ", "in", 30, 50)   # normalised key
    assert again["cached"] and len(calls) == 1
    assert storage.count_today("adzuna", "cache_hit") == 1
    monkeypatch.setattr(config, "CACHE_TTL_HOURS", 0)                       # expire everything
    assert not search_postings("Data Analyst", "Bangalore", "in", 30, 50)["cached"]
    assert len(calls) == 2


def test_budget_exhaustion_blocks_requests(live, monkeypatch):
    monkeypatch.setitem(config.DAILY_BUDGET, "adzuna", 0)
    calls = fake_http(monkeypatch, [])
    with pytest.raises(ProviderError, match="budget"):
        search_postings("Data Analyst", "Bangalore", "in", 30, 50)
    assert calls == []


def test_evaluation_reserve_only_held_back_in_development(monkeypatch):
    monkeypatch.setitem(config.DAILY_BUDGET, "adzuna", 100)
    monkeypatch.setattr(config, "EVAL_RESERVE_PCT", 30)
    monkeypatch.setattr(config, "MODE", "live")
    assert storage.usable_budget("adzuna") == 70
    monkeypatch.setattr(config, "MODE", "demo")
    assert storage.usable_budget("adzuna") == 100


def test_mock_mode_never_calls_http(monkeypatch):
    calls = fake_http(monkeypatch, [])
    r = search_postings("Data Analyst", "Bangalore", "in", 30, 50)
    assert r["provider"] == "simulated" and calls == []
    assert all(p["source"] == "simulated" for p in r["postings"])


def test_messy_records_are_skipped_not_fatal(live, monkeypatch):
    messy = {"count": "N/A", "results": [
        {"id": None, "title": "Data Analyst", "company": None, "location": None, "created": 12345,
         "salary_min": "N/A", "salary_max": None, "redirect_url": None, "description": None},
        {"id": None, "title": "Data Analyst", "company": {"display_name": "Other"}, "redirect_url": "u2"},
        "not-a-dict",
    ]}
    fake_http(monkeypatch, [FakeResp(200, messy)])
    r = search_postings("Data Analyst", "Bangalore", "in", 30, 50)
    assert len(r["postings"]) == 2 and r["total_reported"] == 0
    assert len({p["id"] for p in r["postings"]}) == 2          # missing ids don't collapse
    assert r["postings"][0]["salary_min"] is None


def test_pagination_keeps_search_title(live, monkeypatch):
    page = {"count": 60, "results": [{"id": i, "title": f"Other title {i}", "company": {"display_name": "A"}}
                                     for i in range(50)]}
    seen = []

    def _request(method, url, **kw):
        seen.append(kw["params"]["title_only"])
        return FakeResp(200, page if len(seen) == 1 else {"count": 60, "results": []})
    monkeypatch.setattr(requests, "request", _request)
    search_postings("Data Analyst", "Bangalore", "in", 30, 100)
    assert seen == ["Data Analyst", "Data Analyst"]
