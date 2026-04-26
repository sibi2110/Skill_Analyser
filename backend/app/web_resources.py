from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WebResult:
    title: str
    url: str


def search_web(skill: str, max_results: int = 5) -> list[WebResult]:
    """
    Best-effort web search for learning resources.

    Uses `duckduckgo-search` when available. If anything fails (no network,
    package missing, etc.), returns a small, deterministic fallback list.
    """
    query = f"{skill} beginner tutorial official documentation"

    try:
        from duckduckgo_search import DDGS  # type: ignore

        results: list[WebResult] = []
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                title = (item.get("title") or "").strip()
                url = (item.get("href") or "").strip()
                if title and url:
                    results.append(WebResult(title=title, url=url))
        if results:
            return results[:max_results]
    except Exception:
        pass

    # Fallback: safe defaults; not exhaustive.
    fallback: list[WebResult] = [
        WebResult(title=f"{skill} (MDN)", url="https://developer.mozilla.org/"),
        WebResult(title=f"{skill} (freeCodeCamp)", url="https://www.freecodecamp.org/"),
        WebResult(title=f"{skill} (Coursera search)", url="https://www.coursera.org/search"),
        WebResult(title=f"{skill} (YouTube search)", url="https://www.youtube.com/results?search_query=programming"),
    ]
    return fallback[:max_results]

