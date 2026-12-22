"""Planning, section writing and merging."""
from __future__ import annotations

import re

from langgraph.types import Send

from model import generate
from schemas import Plan, State, Task

ORCH_SYSTEM = """You are a senior technical writer. Outline one technical blog post.
- 5 to 7 tasks with ids 1..n, each with a goal, 3-5 bullets and target_words (150-350).
- First task is the introduction. Last task is "Conclusion and key takeaways".
- No two tasks may cover the same point.
- tutorial: ordered steps with requires_code=true where code helps.
- news_roundup: only events found in the sources, no tutorials.
- Never plan claims that the sources cannot support for recent or product-specific facts.
"""

WORKER_SYSTEM = """You write ONE section of a technical blog in Markdown.
- Start with "## <Section title>". Cover the bullets; stay close to the target words.
- Do not repeat material that the outline gives to other sections.
- Cite a source as [S1] right after the sentence it supports, and only if its text says so.
- NEVER write URLs, links, images or a references list.
- Never invent statistics, dates, papers or announcements. If the sources do not support a needed
  fact, say that reliable evidence was not found.
- If requires_code is true, include a short fenced code example.
"""


def orchestrator_node(state: State) -> dict:
    evidence = state.get("evidence", [])
    if state["mode"] == "open_book" and not evidence:
        plan = Plan(blog_title=f"{state['subject']}: not enough reliable evidence", audience="Readers",
                    tone="Factual", blog_kind="news_roundup",
                    tasks=[Task(id=1, title="No verified updates", goal="Explain the gap",
                                bullets=["No dated sources found"])])
        return {"plan": plan.model_dump()}

    listing = "\n".join(f"[{e['id']}] {e['title']}: {e['snippet'][:220]}" for e in evidence)
    plan = generate(Plan, ORCH_SYSTEM, (
        f"Subject: {state['subject']}\nOriginal request: {state['topic']}\n"
        f"Blog kind: {state['blog_kind']}\nMode: {state['mode']}\nAs-of: {state['as_of']}\n\n"
        f"Sources:\n{listing or 'none'}"), max_tokens=2200)
    plan.blog_kind = state["blog_kind"]
    plan.tasks = plan.tasks[:7]
    for number, task in enumerate(plan.tasks, 1):
        task.id = number
    return {"plan": plan.model_dump()}


def relevant_sources(task: dict, evidence: list[dict], limit: int = 4) -> list[dict]:
    """Token-aware context: each section gets only the sources that match it best."""
    words = set(re.findall(r"[a-z]{4,}", " ".join([task["title"], task["goal"], *task["bullets"]]).lower()))

    def overlap(item):
        return len(words & set(re.findall(r"[a-z]{4,}", (item["title"] + " " + item["snippet"]).lower())))

    return sorted(evidence, key=overlap, reverse=True)[:limit]


def fanout(state: State):
    outline = "; ".join(t["title"] for t in state["plan"]["tasks"])
    return [Send("worker", {
        "task": task, "outline": outline, "plan": state["plan"], "subject": state["subject"],
        "mode": state["mode"], "evidence": relevant_sources(task, state.get("evidence", [])),
    }) for task in state["plan"]["tasks"]]


def worker_node(payload: dict) -> dict:
    task, plan = payload["task"], payload["plan"]
    if payload["mode"] == "open_book" and not payload["evidence"]:
        text = f"## {task['title']}\n\nNo reliable, dated sources were found for the requested time range."
        return {"sections": [(task["id"], text)]}

    sources = "\n".join(f"[{e['id']}] ({e['published_at'] or 'undated'}) {e['title']}: {e['snippet'][:900]}"
                        for e in payload["evidence"])
    text = generate(None, WORKER_SYSTEM, (
        f"Blog: {plan['blog_title']} (subject: {payload['subject']})\nAudience: {plan['audience']}\n"
        f"Tone: {plan['tone']}\nKind: {plan['blog_kind']}\nFull outline: {payload['outline']}\n\n"
        f"Section: {task['title']}\nGoal: {task['goal']}\nTarget words: {task['target_words']}\n"
        f"requires_code: {task['requires_code']}\nBullets:\n- " + "\n- ".join(task["bullets"])
        + f"\n\nSources:\n{sources or 'none'}"), max_tokens=1800).strip()
    if not text.startswith("## "):
        text = f"## {task['title']}\n\n" + re.sub(r"^#+ .*\n", "", text)
    return {"sections": [(task["id"], text)]}


def merge_content(state: State) -> dict:
    body = "\n\n".join(md for _, md in sorted(state["sections"], key=lambda s: s[0]))
    return {"merged_md": f"# {state['plan']['blog_title']}\n\n{body.strip()}\n"}
