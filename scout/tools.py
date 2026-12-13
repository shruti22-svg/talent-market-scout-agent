"""The LangChain tool bound to the LLM. The model decides the arguments
(title variants, location, recency window, how many results); we execute it."""
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from scout.jobs_api import ProviderError, search_postings


@tool(response_format="content_and_artifact")
def search_jobs(
    titles: list[str],
    location: str,
    country_code: str,
    max_days_old: int = 30,
    max_results_per_title: int = 100,
    state: Annotated[dict, InjectedState] = None,  # injected by LangGraph, hidden from the model
):
    """Search a real jobs API for postings.

    Args:
        titles: 1-4 job title variants to search (e.g. ["Data Analyst", "Business Analyst"]).
        location: city or region (e.g. "Bangalore"); use the country name to search country-wide.
        country_code: ISO 3166 alpha-2 lowercase country code, e.g. "in", "us", "gb".
        max_days_old: only include postings from the last N days (1-90).
        max_results_per_title: how many postings to fetch per title (10-150).
    """
    simulated = (state or {}).get("data_mode") == "simulated"
    per_title = max(10, min(int(max_results_per_title), 150))
    postings, sources, lines = [], [], []
    for title in titles[:4]:
        try:
            r = search_postings(title, location, country_code, max_days_old, per_title, simulated)
        except ProviderError as e:
            lines.append(f"'{title}': ERROR {e}")
            sources.append({"title": title, "provider": "none", "error": str(e)})
            continue
        except Exception as e:  # unexpected data/code error: report it, never crash the run
            msg = f"unexpected error ({type(e).__name__})"
            lines.append(f"'{title}': ERROR {msg}")
            sources.append({"title": title, "provider": "none", "error": msg})
            continue
        postings.extend(r["postings"])
        sources.append({"title": title, "provider": r["provider"], "cached": r["cached"],
                        "retrieved_at": r["retrieved_at"], "returned": len(r["postings"]),
                        "total_reported": r["total_reported"], "errors": r["errors"]})
        lines.append(f"'{title}' in {location}: {len(r['postings'])} postings returned "
                     f"(API reports {r['total_reported']} total, source={r['provider']}, cached={r['cached']})")
    # content -> short summary the model can read; artifact -> full data for the graph
    return "\n".join(lines), {"postings": postings, "sources": sources}
