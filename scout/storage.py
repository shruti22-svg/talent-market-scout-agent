"""Lightweight SQLite storage for (1) the job-data cache and (2) API usage tracking
and request budgets. One small file, no external services."""
import hashlib
import json
import sqlite3
import threading
import time
from datetime import date, datetime, timezone

from scout import config

_lock = threading.Lock()  # parallel batch nodes may log at the same time
_conn = None


def _db() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(config.DATA_DIR / "scout.db", check_same_thread=False)
        _conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS cache (
                key TEXT PRIMARY KEY, provider TEXT, payload TEXT, fetched_at REAL);
            CREATE TABLE IF NOT EXISTS events (
                ts REAL, day TEXT, provider TEXT, kind TEXT, ok INTEGER,
                ms INTEGER, tokens INTEGER, detail TEXT);
            """
        )
    return _conn


def reset_for_tests(path):
    """Point storage at a throwaway database (used by pytest)."""
    global _conn
    _conn = None
    config.DATA_DIR = path


# ------------------------------------------------------------------ caching
def cache_key(provider: str, **params) -> str:
    """Normalised search parameters -> stable key (case/space insensitive)."""
    norm = {k: str(v).strip().lower() for k, v in sorted(params.items())}
    return provider + ":" + hashlib.sha256(json.dumps(norm).encode()).hexdigest()[:24]


def cache_get(key: str):
    """Return (payload, fetched_at_iso) if a fresh entry exists, else None."""
    with _lock:
        row = _db().execute("SELECT payload, fetched_at FROM cache WHERE key=?", (key,)).fetchone()
    if not row:
        return None
    payload, fetched_at = row
    if time.time() - fetched_at > config.CACHE_TTL_HOURS * 3600:
        return None  # expired -> never reuse
    return json.loads(payload), _iso(fetched_at)


def cache_put(key: str, provider: str, payload) -> str:
    now = time.time()
    with _lock:
        _db().execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?)", (key, provider, json.dumps(payload), now))
        _db().commit()
    return _iso(now)


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


# ------------------------------------------------------------ usage tracking
def log_event(provider: str, kind: str, ok: bool = True, ms: int = 0, tokens: int = 0, detail: str = ""):
    """kind: request | cache_hit | cache_miss | fallback | error | run | budget_block"""
    with _lock:
        _db().execute(
            "INSERT INTO events VALUES (?,?,?,?,?,?,?,?)",
            (time.time(), date.today().isoformat(), provider, kind, int(ok), int(ms), int(tokens), detail[:300]),
        )
        _db().commit()


def count_today(provider: str, kind: str = "request") -> int:
    with _lock:
        row = _db().execute(
            "SELECT COUNT(*) FROM events WHERE day=? AND provider=? AND kind=?",
            (date.today().isoformat(), provider, kind),
        ).fetchone()
    return row[0]


def usable_budget(provider: str) -> int:
    """Daily budget usable right now. In 'live' mode the configured reserve
    percentage is held back."""
    budget = config.DAILY_BUDGET.get(provider, 0)
    if config.MODE == "live":
        budget = int(budget * (100 - config.EVAL_RESERVE_PCT) / 100)
    return budget


def has_budget(provider: str) -> bool:
    ok = count_today(provider) < usable_budget(provider)
    if not ok:
        log_event(provider, "budget_block", ok=False, detail="internal daily budget reached")
    return ok


def usage_summary() -> list[dict]:
    """Per-provider numbers for today, for the monitoring tab."""
    rows = []
    for p in ["gemini", "groq", "adzuna", "jooble"]:
        with _lock:
            r = _db().execute(
                """SELECT
                     SUM(kind='request'), SUM(kind='request' AND ok=0), AVG(CASE WHEN kind='request' THEN ms END),
                     SUM(tokens), SUM(kind='cache_hit'), SUM(kind='cache_miss'), SUM(kind='fallback'),
                     SUM(kind='budget_block')
                   FROM events WHERE day=? AND provider=?""",
                (date.today().isoformat(), p),
            ).fetchone()
        req = r[0] or 0
        rows.append({
            "provider": p, "requests_today": req, "failed_requests": r[1] or 0,
            "avg_response_ms": int(r[2] or 0), "tokens_today": r[3] or 0,
            "cache_hits": r[4] or 0, "cache_misses": r[5] or 0, "fallbacks_from": r[6] or 0,
            "budget_blocks": r[7] or 0,
            "daily_budget": config.DAILY_BUDGET.get(p, 0), "usable_now": usable_budget(p),
            "remaining_internal": max(usable_budget(p) - req, 0),
        })
    return rows


def recent_events(limit: int = 30) -> list[dict]:
    with _lock:
        rows = _db().execute(
            "SELECT ts, provider, kind, ok, ms, tokens, detail FROM events ORDER BY ts DESC LIMIT ?", (limit,)
        ).fetchall()
    return [
        {"time": _iso(r[0]), "provider": r[1], "event": r[2], "ok": bool(r[3]), "ms": r[4], "tokens": r[5], "detail": r[6]}
        for r in rows
    ]
