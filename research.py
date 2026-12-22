"""Topic routing and evidence collection. Evidence comes straight from Tavily, never from an LLM."""
from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from credentials import visitor
from tavily import TavilyClient

from model import LLMError, generate
from schemas import RouterDecision, State
from sources import authority, is_placeholder, is_reachable, parse_date

ROUTER_SYSTEM = """You route topics for a technical blog writer.
- subject: expand abbreviations using the software/AI context. "Google ADK" is Google's Agent
  Development Kit, not Android Open Accessory.
- mode closed_book: timeless theory (maths, basic CS). hybrid: named tools, frameworks, models,
  products. open_book: the user asks for news or recent developments.
- blog_kind: tutorial for "how to / build / implement"; comparison for "vs"; explainer otherwise.
  Never news_roundup unless a roundup or news is explicitly requested.
- queries: up to 4 specific searches using the expanded name (official docs, paper, tutorial, limitations).
"""

ROUNDUP = re.compile(r"\b(round[- ]?up|weekly|news|this week|last week)\b", re.I)
RECENT = re.compile(r"\b(latest|recent|today|new in|this month|(?:last|past) (?:\d+ )?(?:days?|weeks?|months?))\b", re.I)
HOW_TO = re.compile(r"\b(how to|build|implement|tutorial|step[- ]by[- ]step)\b", re.I)


def time_window(topic: str) -> int:
    text = topic.lower()
    match = re.search(r"(?:last|past) (\d+) (day|week|month)", text)
    if match:
        return int(match[1]) * {"day": 1, "week": 7, "month": 30}[match[2]]
    if re.search(r"today", text):
        return 1
    if re.search(r"week", text):
        return 7
    return 30


def router_node(state: State) -> dict:
    topic = state["topic"]
    notices = []
    try:
        decision = generate(RouterDecision, ROUTER_SYSTEM,
                            f"Topic: {topic}\nAs-of date: {state['as_of']}", max_tokens=600)
    except LLMError:
        decision = RouterDecision(subject=topic, mode="hybrid", blog_kind="explainer", queries=[topic])
        notices.append("The topic router was unavailable, so default routing was used.")

    # Explicit words in the topic override the model's guess.
    mode, kind = decision.mode, decision.blog_kind
    if ROUNDUP.search(topic):
        mode, kind = "open_book", "news_roundup"
    else:
        if RECENT.search(topic):
            mode = "open_book"
        elif mode == "open_book":
            mode = "hybrid"
        if kind == "news_roundup":
            kind = "explainer"
        if HOW_TO.search(topic):
            kind = "tutorial"

    needs = mode != "closed_book" or state.get("always_cite", True)
    queries = list(dict.fromkeys(q.strip() for q in decision.queries if q.strip()))[:4] or [decision.subject]
    return {
        "subject": decision.subject, "mode": mode, "blog_kind": kind,
        "needs_research": needs, "queries": queries if needs else [],
        "recency_days": time_window(topic) if mode == "open_book" else 3650,
        "notices": notices,
    }


def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"


def _search(query: str, state: State) -> list[dict]:
    options = {"max_results": 6, "search_depth": "basic"}
    if state["mode"] == "open_book":
        end = date.fromisoformat(state["as_of"])
        options.update(topic="news", start_date=str(end - timedelta(days=state["recency_days"])),
                       end_date=str(end + timedelta(days=1)))
    return TavilyClient(api_key=visitor.get().tavily).search(query, **options).get("results", [])


def research_node(state: State) -> dict:
    if not visitor.get().tavily:
        return {"evidence": [], "notices": ["TAVILY_API_KEY is missing, so no sources were collected."]}

    hits, failed = [], 0
    for query in state["queries"]:
        try:
            hits.extend(_search(query, state))
        except Exception:
            failed += 1

    as_of = date.fromisoformat(state["as_of"])
    cutoff = as_of - timedelta(days=state["recency_days"])
    found = {}
    for hit in hits:
        url = hit.get("url") or ""
        published = parse_date(hit.get("published_date"))
        if not url or url in found or is_placeholder(url) or hit.get("score", 1) < 0.3:
            continue
        if state["mode"] == "open_book" and not (published and cutoff <= published <= as_of):
            continue
        found[url] = {
            "title": (hit.get("title") or url)[:150], "url": url,
            "snippet": " ".join((hit.get("content") or "").split())[:1200],
            "published_at": published.isoformat() if published else None,
            "source": url.split("/")[2], "score": hit.get("score", 0),
        }

    ranked = sorted(found.values(), key=lambda e: (authority(e["url"]), e["score"]), reverse=True)[:16]
    with ThreadPoolExecutor(max_workers=6) as pool:
        alive = list(pool.map(lambda e: is_reachable(e["url"]), ranked))
    evidence = [dict(e, id=f"S{i}") for i, e in enumerate([e for e, ok in zip(ranked, alive) if ok][:10], 1)]

    notices = []
    if failed:
        notices.append(f"{failed} of {len(state['queries'])} searches failed.")
    if len(evidence) < 3:
        notices.append(f"Limited evidence: only {len(evidence)} reliable source(s) found.")
    return {"evidence": evidence, "notices": notices}
