"""Citation checks and saving. Only URLs collected by research can reach the article."""
from __future__ import annotations

import re
from pathlib import Path

from model import LLMError, generate
from schemas import State, UnsupportedClaims

VERIFY_SYSTEM = """You fact-check claims against source text. For each numbered claim, decide whether its
source text directly supports it. Return the numbers of the claims that are NOT supported."""

CODE_BLOCK = re.compile(r"(```.*?```|~~~.*?~~~)", re.S)
CITATION = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")


def strip_links(text: str) -> str:
    """Remove every link, image, raw URL and HTML tag that the writer produced."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]*)\]\((?:[^()]|\([^)]*\))*\)", lambda m: "" if m[1].lower() == "source" else m[1], text)
    text = re.sub(r"(?m)^\s*\[[^\]]+\]:\s*\S+.*$", "", text)
    text = re.sub(r"<[^>\n]*(?:https?:|href=|src=)[^>\n]*>", "", text)
    return re.sub(r"(?<![`\w])(?:https?://|www\.)[^\s)\]`>]+", "", text)


def _sentences(prose: str):
    for match in re.finditer(r"[^\n]+?(?:[.!?](?:\s*\[S[\d, S]+\])*(?=\s|$)|$)", prose, re.M):
        if CITATION.search(match[0]):
            yield match[0]


def _cited_ids(sentence: str) -> list[str]:
    return [i for group in CITATION.findall(sentence) for i in re.findall(r"S\d+", group)]


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))


def find_unsupported(sentences: list[str], by_id: dict) -> tuple[set[str], bool]:
    """Return (sentences to remove, whether the AI check completed)."""
    bad, to_check = set(), []
    for sentence in sentences:
        ids = [i for i in _cited_ids(sentence) if i in by_id]
        source = " ".join(f"{by_id[i]['title']} {by_id[i]['snippet']} {by_id[i]['published_at'] or ''}" for i in ids)
        claim = CITATION.sub("", sentence).strip()
        claim = re.sub(r"^(\d+\.|[-*])\s+", "", claim)
        if not ids or _numbers(claim) - _numbers(source):
            bad.add(sentence)       # unknown source, or a number the source never mentions
        else:
            to_check.append((sentence, claim, source[:900]))

    complete = True
    for start in range(0, len(to_check), 6):
        batch = to_check[start:start + 6]
        prompt = "\n\n".join(f"Claim {n}: {c}\nSource text: {s}" for n, (_, c, s) in enumerate(batch, 1))
        try:
            result = generate(UnsupportedClaims, VERIFY_SYSTEM, prompt, max_tokens=600)
            bad |= {batch[n - 1][0] for n in result.unsupported if 0 < n <= len(batch)}
        except LLMError:
            complete = False
    return bad, complete


def validate_node(state: State) -> dict:
    by_id = {e["id"]: e for e in state.get("evidence", [])}
    parts = CODE_BLOCK.split(state["merged_md"])
    for i in range(0, len(parts), 2):               # even indexes are prose, odd are code
        parts[i] = strip_links(parts[i])

    sentences = [s for i in range(0, len(parts), 2) for s in _sentences(parts[i])]
    bad, complete = find_unsupported(sentences, by_id)

    used: list[str] = []

    def link(match):
        links = []
        for source_id in re.findall(r"S\d+", match[1]):
            if source_id in by_id:
                if source_id not in used:
                    used.append(source_id)
                url = by_id[source_id]["url"].replace("(", "%28").replace(")", "%29")
                links.append(f"[[{used.index(source_id) + 1}]]({url})")
        return " ".join(links)

    for i in range(0, len(parts), 2):
        for sentence in bad:
            parts[i] = parts[i].replace(sentence, "")
        parts[i] = re.sub(r"(?m)^[ \t]*(?:[-*]|\d+\.)[ \t]*$\n?", "", parts[i])
        parts[i] = CITATION.sub(link, parts[i])
    text = re.sub(r"\n{3,}", "\n\n", "".join(parts)).strip()

    notices = []
    if bad:
        notices.append(f"Removed {len(bad)} claim(s) that their cited source did not support.")
    if not complete:
        notices.append("Some citations could not be AI-verified. Check them before publishing.")
    if used:
        rows = []
        for number, source_id in enumerate(used, 1):
            e = by_id[source_id]
            title = re.sub(r"[\[\]\n]", " ", e["title"])
            url = e["url"].replace("(", "%28").replace(")", "%29")
            rows.append(f"{number}. [{title}]({url}) ({e['published_at'] or 'date not provided'})")
        text += "\n\n## References\n\n" + "\n".join(rows)
    elif state.get("needs_research"):
        text += "\n\n> Reliable supporting evidence was not found. Treat this article as unverified."
        notices.append("The article has no verified citations.")
    return {"merged_md": text + "\n", "notices": notices}


def safe_slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:80] or "blog"


def save_node(state: State) -> dict:
    slug = safe_slug(state["plan"]["blog_title"])
    path = Path(f"{slug}_{state['run_id']}.md")
    path.write_text(state["final"], encoding="utf-8")
    return {"saved_path": str(path)}
