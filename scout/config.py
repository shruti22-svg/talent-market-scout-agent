"""All settings in one place, read from environment variables (.env locally,
hosting-platform secrets when deployed). Nothing secret is ever hard-coded."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


# ---- Execution mode -------------------------------------------------------
# mock : no network at all, simulated LLM + simulated job data (tests, offline)
# live : real APIs for development; the evaluation reserve is NOT usable
# demo : real APIs with full budget and per-session limits
MODE = os.getenv("SCOUT_MODE", "live").strip().lower()
if MODE not in {"mock", "live", "demo"}:
    MODE = "live"

# ---- LLM providers (primary first) ----------------------------------------
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
LLM_TIMEOUT_SECONDS = _int("LLM_TIMEOUT_SECONDS", 60)

# ---- Job data providers ---------------------------------------------------
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
JOOBLE_API_KEY = os.getenv("JOOBLE_API_KEY", "")  # optional secondary provider

# ---- Quota management -----------------------------------------------------
# Internal daily request budgets per provider (our own counters, not official quotas).
DAILY_BUDGET = {
    "adzuna": _int("ADZUNA_DAILY_BUDGET", 200),
    "jooble": _int("JOOBLE_DAILY_BUDGET", 100),
    "gemini": _int("GEMINI_DAILY_BUDGET", 300),
    "groq": _int("GROQ_DAILY_BUDGET", 800),
}
# Percentage of each daily budget reserved in live mode (released in demo mode).
EVAL_RESERVE_PCT = _int("EVAL_RESERVE_PCT", 30)
MAX_RUNS_PER_SESSION = _int("MAX_RUNS_PER_SESSION", 8)
MAX_RUNS_PER_DAY = _int("MAX_RUNS_PER_DAY", 80)
CACHE_TTL_HOURS = _int("CACHE_TTL_HOURS", 12)

# ---- Agent behaviour ------------------------------------------------------
MIN_POSTINGS = _int("MIN_POSTINGS", 20)        # below this -> broaden the search
MAX_BROADEN_RETRIES = 2
MAX_POSTINGS = _int("MAX_POSTINGS", 250)       # cap on postings kept per run
BATCH_SIZE = _int("BATCH_SIZE", 40)            # postings per LLM analysis batch
MAX_CLARIFY_ROUNDS = 2                         # after this, proceed with assumptions

# ---- Storage --------------------------------------------------------------
DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)


def available_llm_providers() -> list[str]:
    """LLM providers that have credentials configured, in priority order."""
    providers = []
    if GOOGLE_API_KEY:
        providers.append("gemini")
    if GROQ_API_KEY:
        providers.append("groq")
    return providers
