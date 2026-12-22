from __future__ import annotations

import logging
import re
import uuid
import zipfile
from datetime import date
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from credentials import Visitor, use_keys
from main import app
from model import LLMError, check_provider
from tavily import TavilyClient
from validate import safe_slug

IMAGE_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>images/[^)]+)\)\n?(?:\*(?P<cap>.+)\*)?")
STAGES = {"router": "Topic routed", "research": "Sources collected", "orchestrator": "Plan ready",
          "worker": "Section written", "merge": "Sections merged", "validate": "Citations checked",
          "illustrate": "Images processed", "save": "Blog saved"}
IMAGE_MODES = {"Web images (free, openly licensed)": "web", "Generate with Gemini (needs quota)": "gemini",
               "No images": "none"}


def article_images(md: str) -> list[Path]:
    """Local images used by this article only."""
    root = Path("images").resolve()
    files = []
    for match in IMAGE_RE.finditer(md):
        path = Path(match["src"])
        if path.is_file() and root in path.resolve().parents and path not in files:
            files.append(path)
    return files


def bundle_zip(files: list[Path], md_text: str = "", md_name: str = "") -> bytes:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        if md_name:
            archive.writestr(md_name, md_text)
        for path in files:
            archive.write(path, arcname=path.as_posix())
    return buffer.getvalue()


def render_markdown(md: str) -> None:
    last = 0
    for match in IMAGE_RE.finditer(md):
        st.markdown(md[last:match.start()])
        path = Path(match["src"])
        if path in article_images(md):
            st.image(str(path))
            st.caption(match["cap"] or match["alt"])
        else:
            st.warning(f"Image file is missing: {path.name}")
        last = match.end()
    st.markdown(md[last:])


def run_graph(inputs, run_id: str) -> None:
    """inputs=None resumes the saved run from the step that failed."""
    config = {"configurable": {"thread_id": run_id}, "max_concurrency": 2}
    st.session_state.pop("error", None)
    with use_keys(Visitor(tavily_key, gemini_key, groq_key)), st.status("Writing your blog", expanded=True) as status:
        try:
            for update in app.stream(inputs, config, stream_mode="updates"):
                for node in update:
                    status.write(STAGES.get(node, node))
                    st.session_state["logs"].append(f"{run_id}: {STAGES.get(node, node)}")
            status.update(label="Done", state="complete", expanded=False)
            st.session_state.pop("failed_run", None)
        except Exception as error:
            logging.warning("Run failed (%s)", type(error).__name__)
            message = str(error) if isinstance(error, LLMError) else f"Unexpected error: {type(error).__name__}"
            st.session_state["error"] = message
            st.session_state["failed_run"] = run_id
            st.session_state["logs"].append(f"{run_id}: {message}")
            status.update(label="Stopped. Finished steps are kept.", state="error")
    st.session_state["out"] = dict(app.get_state(config).values)
    saved = st.session_state["out"].get("saved_path")
    if saved:
        st.session_state.setdefault("history", set()).add(Path(saved))


def clear_api_key_results() -> None:
    st.session_state.pop("api_key_results", None)


def _safe_api_error(error: Exception) -> str:
    if isinstance(error, LLMError):
        return str(error)
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    if isinstance(status, int):
        return f"Failed (HTTP {status})"
    return f"Failed ({type(error).__name__})"


def check_api_keys(tavily_key: str, gemini_key: str, groq_key: str) -> dict[str, str]:
    """Make small live requests and retain only sanitized per-provider results."""
    results = {}
    with use_keys(Visitor(tavily_key, gemini_key, groq_key)):
        try:
            TavilyClient(api_key=tavily_key).search("API connection test", max_results=1)
            results["Tavily"] = "Connected"
        except Exception as error:
            results["Tavily"] = _safe_api_error(error)

        for provider, key in (("Gemini", gemini_key), ("Groq", groq_key)):
            if not key:
                continue
            try:
                check_provider(provider.lower())
                results[provider] = "Connected"
            except Exception as error:
                results[provider] = _safe_api_error(error)
    return results


def past_blogs() -> list[Path]:
    files = [p for p in st.session_state.get("history", []) if p.is_file()]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)[:50]


def blog_title(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    return next((line[2:] for line in text.splitlines() if line.startswith("# ")), path.stem)


st.set_page_config(page_title="InkCanvas · AI Blog & Image Studio", layout="wide")
st.title("InkCanvas · AI Blog & Image Studio")
st.session_state.setdefault("logs", [])
st.session_state.setdefault("out", {})

with st.sidebar:
    st.header("Your API keys")
    st.caption("Each run uses your Tavily key and at least one LLM key. Gemini is tried first when both are supplied.")
    tavily_key = st.text_input("Tavily API key", type="password", on_change=clear_api_key_results).strip()
    gemini_key = st.text_input("Gemini API key", type="password", on_change=clear_api_key_results).strip()
    groq_key = st.text_input("Groq API key", type="password", on_change=clear_api_key_results).strip()
    ready = bool(tavily_key and (gemini_key or groq_key))
    test_keys_clicked = st.button("Test API keys", disabled=not ready)
    if test_keys_clicked:
        st.session_state["api_key_results"] = check_api_keys(tavily_key, gemini_key, groq_key)
    for provider, result in st.session_state.get("api_key_results", {}).items():
        if result == "Connected":
            st.success(f"{provider}: {result}")
        else:
            st.error(f"{provider}: {result}")
    st.header("New blog")
    topic = st.text_area("Topic", height=120)
    as_of = st.date_input("As-of date", value=date.today())
    image_label = st.radio("Images", [label for label, mode in IMAGE_MODES.items() if mode != "gemini" or gemini_key])
    always_cite = st.checkbox("Always add sources", value=True)
    generate_clicked = st.button("Generate blog", type="primary", disabled=not ready)
    resume_clicked = "failed_run" in st.session_state and st.button("Resume failed run", disabled=not ready)

    st.divider()
    st.subheader("Past blogs")
    files = past_blogs()
    if files:
        chosen = st.selectbox("Saved blog", files, format_func=blog_title, label_visibility="collapsed")
        if st.button("Load blog"):
            st.session_state["out"] = {"final": chosen.read_text(encoding="utf-8"), "saved_path": str(chosen)}
            st.session_state.pop("error", None)
    else:
        st.caption("Generated blogs will appear here.")

if generate_clicked:
    if not topic.strip():
        st.warning("Enter a topic first.")
    else:
        run_id = uuid.uuid4().hex
        run_graph({"topic": topic.strip(), "as_of": as_of.isoformat(), "run_id": run_id,
                   "image_mode": IMAGE_MODES[image_label], "always_cite": always_cite}, run_id)
        if "failed_run" in st.session_state:
            st.rerun()
elif resume_clicked:
    run_graph(None, st.session_state["failed_run"])
    st.rerun()

out = st.session_state["out"]
if "error" in st.session_state:
    st.error(st.session_state["error"])
for notice in out.get("notices", []):
    st.info(notice)

tabs = st.tabs(["Plan", "Evidence", "Preview", "Images", "Logs"])
final = out.get("final", "")
images = article_images(final)

with tabs[0]:
    plan = out.get("plan")
    if plan:
        st.subheader(plan["blog_title"])
        st.write(f"Audience: {plan['audience']}. Tone: {plan['tone']}. Kind: {plan['blog_kind']}.")
        st.dataframe(pd.DataFrame(plan["tasks"])[["id", "title", "goal", "target_words"]], hide_index=True)
    else:
        st.info("No plan to show.")

with tabs[1]:
    if out.get("evidence"):
        table = pd.DataFrame(out["evidence"])[["id", "title", "published_at", "source", "url"]]
        st.dataframe(table, hide_index=True, column_config={"url": st.column_config.LinkColumn("url")})
    else:
        st.info("No evidence to show. Loaded blogs list their sources under References.")

with tabs[2]:
    if final:
        name = Path(out.get("saved_path") or safe_slug("blog") + ".md").name
        st.download_button("Download Markdown", final, file_name=name, mime="text/markdown")
        st.download_button("Download ZIP (Markdown and images)", bundle_zip(images, final, name),
                           file_name=f"{Path(name).stem}.zip", mime="application/zip")
        render_markdown(final)
    else:
        st.info("Enter a topic and click Generate blog.")

with tabs[3]:
    for path in images:
        st.image(str(path), caption=path.name)
    if not images:
        st.info("This blog has no images.")

with tabs[4]:
    st.text_area("Event log", "\n".join(st.session_state["logs"][-100:]), height=400)
