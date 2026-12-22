"""Offline tests: every external API is replaced by a fake."""
import zipfile
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import httpx as httpx2
import pytest
from PIL import Image

from credentials import Visitor, use_keys, visitor
import images
import main
import model
import research
import validate
from schemas import ImagePlan, Plan, RouterDecision, UnsupportedClaims

_buffer = BytesIO()
Image.new("RGB", (4, 4), "blue").save(_buffer, "PNG")
PNG = _buffer.getvalue()
EVIDENCE = [{"id": "S1", "title": "ADK docs", "url": "https://google.github.io/adk-docs/",
             "snippet": "Agent Development Kit builds agents.", "published_at": None}]


class ApiError(Exception):
    def __init__(self, code, text=""):
        super().__init__(text)
        self.status_code = code


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(model, "sleep", lambda seconds: None)
    with use_keys(Visitor("test", "gemini-test", "groq-test")):
        yield


def test_httpx2_network_error_falls_back_to_groq(monkeypatch):
    calls = []
    def offline(*args):
        calls.append(1)
        raise httpx2.ConnectError("No route to host")
    monkeypatch.setattr(model, "_call_gemini", offline)
    monkeypatch.setattr(model, "_call_groq", lambda *a: "from groq")
    assert model.generate(None, "s", "h") == "from groq"
    assert len(calls) == model.MAX_ATTEMPTS


def test_429_is_bounded_and_readable(monkeypatch):
    calls = []
    def limited(*args):
        calls.append(1)
        raise ApiError(429, "Please try again in 2s")
    monkeypatch.setattr(model, "_call_gemini", limited)
    monkeypatch.setattr(model, "_call_groq", limited)
    with pytest.raises(model.LLMError, match="429"):
        model.generate(None, "s", "h")
    assert len(calls) == 2 * model.MAX_ATTEMPTS


def test_daily_quota_is_not_retried(monkeypatch):
    calls = []
    def daily(*args):
        calls.append(1)
        raise ApiError(429, "quotaId: GenerateRequestsPerDay")
    monkeypatch.setattr(model, "_call_gemini", daily)
    monkeypatch.setattr(model, "_call_groq", lambda *a: "ok")
    assert model.generate(None, "s", "h") == "ok"
    assert model.generate(None, "s", "h") == "ok"
    assert len(calls) == 1


def test_provider_check_uses_small_validated_request(monkeypatch):
    seen = []
    monkeypatch.setattr(model, "_ask", lambda *args: seen.append(args))

    model.check_provider("gemini")

    assert seen == [("gemini", "Reply with only OK.", "OK", None, 128)]


def test_gemini_check_error_includes_safe_detail_without_key(monkeypatch):
    with use_keys(Visitor("tavily-test", "AIzaSy123456789012345", "")):
        monkeypatch.setattr(model, "_call_gemini",
                            lambda *args: (_ for _ in ()).throw(RuntimeError(
                                "Could not resolve API token from the environment: key=AIzaSy123456789012345")))

        with pytest.raises(model.LLMError) as error:
            model.check_provider("gemini")

    assert "Could not resolve API token from the environment" in str(error.value)
    assert "AIzaSy123456789012345" not in str(error.value)


def test_pasted_gemini_key_uses_developer_api_not_environment_vertexai(monkeypatch):
    options = {}

    def fake_client(**kwargs):
        options.update(kwargs)
        return object()

    monkeypatch.setattr(model.genai, "Client", fake_client)
    model._gemini_client()

    assert options["api_key"] == "gemini-test"
    assert options["vertexai"] is False


def test_gemini_request_keeps_client_alive(monkeypatch):
    lifecycle = {"closed": False}

    class FakeModels:
        def generate_content(self, **kwargs):
            assert not lifecycle["closed"]
            return SimpleNamespace(text="OK")

    class FakeClient:
        def __init__(self):
            self.models = FakeModels()

        def __del__(self):
            lifecycle["closed"] = True

    monkeypatch.setattr(model, "_gemini_client", FakeClient)

    assert model._call_gemini("system", "human", None, 128) == "OK"


class FakeGroq:
    def __init__(self):
        self.bound, self.messages = None, None
    def bind(self, **kwargs):
        self.bound = kwargs
        return self
    def invoke(self, messages):
        self.messages = messages
        return SimpleNamespace(content='{"unsupported": []}')


def test_413_and_400_groq_request_is_small_and_uses_json_mode(monkeypatch):
    fake = FakeGroq()
    monkeypatch.setattr(visitor.get(), "gemini", "")
    monkeypatch.setattr(model, "_groq_client", lambda max_tokens: fake)
    model.generate(UnsupportedClaims, "system", "word " * 40000, max_tokens=2000)
    sent = sum(model.estimate_tokens(m.content) for m in fake.messages)
    assert sent + 2000 <= model.GROQ_TPM
    assert fake.bound == {"response_format": {"type": "json_object"}}


def test_citations(monkeypatch):
    monkeypatch.setattr(validate, "generate", lambda *a, **k: UnsupportedClaims())
    text = ("# T\n\n## A\n\nADK builds agents. [S1] It has 90 million users. [S1] "
            "Unknown thing [S9]. [fake](https://example.com/paper) https://example.com/x\n\n"
            "```python\nurl = 'http://localhost:8000'\n```\n")
    result = validate.validate_node({"merged_md": text, "evidence": EVIDENCE, "needs_research": True})["merged_md"]
    assert "[[1]](https://google.github.io/adk-docs/)" in result
    assert "90 million" not in result and "Unknown thing" not in result
    assert "example.com" not in result and "localhost:8000" in result
    assert "## References" in result and "date not provided" in result


def test_open_book_drops_old_and_fake_sources(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "t")
    hit = lambda url, day: {"url": url, "published_date": day, "content": "x", "score": 0.9}
    monkeypatch.setattr(research, "_search", lambda q, s: [
        hit("https://real.dev/new", "Sat, 19 Dec 2026 10:00:00 GMT"),
        hit("https://real.dev/old", "2025-01-01"), hit("https://example.com/a", "2026-12-20")])
    monkeypatch.setattr(research, "is_reachable", lambda url: True)
    out = research.research_node({"queries": ["q"], "mode": "open_book", "as_of": "2026-12-22", "recency_days": 7})
    assert [e["url"] for e in out["evidence"]] == ["https://real.dev/new"]
    assert out["evidence"][0]["published_at"] == "2026-12-19"


@pytest.mark.parametrize("topic,mode,kind", [
    ("Write a blog on Google ADK", "hybrid", "explainer"),
    ("How to build an agent with ADK", "hybrid", "tutorial"),
    ("Weekly AI roundup", "open_book", "news_roundup")])
def test_routing(monkeypatch, topic, mode, kind):
    monkeypatch.setattr(research, "generate", lambda *a, **k: RouterDecision(
        subject="ADK", mode="open_book", blog_kind="news_roundup", queries=["adk"]))
    out = research.router_node({"topic": topic, "as_of": "2026-12-22"})
    assert (out["mode"], out["blog_kind"]) == (mode, kind)


def fake_llm(schema, system, human, max_tokens=0):
    if schema is RouterDecision:
        return RouterDecision(subject="Agent Development Kit", mode="hybrid", blog_kind="explainer", queries=["adk"])
    if schema is Plan:
        return Plan(blog_title="ADK Guide", audience="devs", tone="clear", tasks=[
            {"id": i, "title": t, "goal": "g", "bullets": ["b"]} for i, t in enumerate(["Intro", "Core"], 1)])
    if schema is UnsupportedClaims:
        return UnsupportedClaims()
    if schema is ImagePlan:
        return ImagePlan(images=[{"heading": "Core", "query": "agent architecture", "alt": "a",
                                  "caption": "c", "prompt": "p"}])
    return "ADK builds agents. [S1]"


def test_api_key_check_makes_per_provider_requests_and_sanitizes_errors(monkeypatch):
    import frontend

    calls = {}

    class FakeTavily:
        def __init__(self, api_key):
            assert api_key == "tavily-test"

        def search(self, query, max_results):
            assert (query, max_results) == ("API connection test", 1)

    def fake_check_provider(provider):
        keys = visitor.get()
        calls[provider] = (keys.gemini, keys.groq)
        if provider == "groq":
            raise ApiError(401, "groq-test must not be shown")

    monkeypatch.setattr(frontend, "TavilyClient", FakeTavily)
    monkeypatch.setattr(frontend, "check_provider", fake_check_provider)

    result = frontend.check_api_keys("tavily-test", "gemini-test", "groq-test")

    assert result == {"Tavily": "Connected", "Gemini": "Connected", "Groq": "Failed (HTTP 401)"}
    assert calls == {"gemini": ("gemini-test", "groq-test"), "groq": ("gemini-test", "groq-test")}
    assert "groq-test" not in repr(result)
    assert frontend._safe_api_error(model.LLMError("gemini failed (401)")) == "gemini failed (401)"


def test_ui_passes_pasted_api_keys_to_run(monkeypatch):
    from streamlit.testing.v1 import AppTest

    import frontend

    received = []

    def fake_stream(inputs, config, stream_mode):
        keys = visitor.get()
        received.append((keys.tavily, keys.gemini, keys.groq))
        yield {"router": {}}

    monkeypatch.setattr(frontend.app, "stream", fake_stream)
    monkeypatch.setattr(frontend.app, "get_state", lambda config: SimpleNamespace(values={}))

    ui = AppTest.from_file(str(Path(__file__).parent / "frontend.py"), default_timeout=30).run()
    generate = next(button for button in ui.button if button.label == "Generate blog")
    assert generate.disabled

    values = {"Tavily API key": "tavily-test", "Gemini API key": "gemini-test",
              "Groq API key": "groq-test"}
    for field in ui.text_input:
        if field.label in values:
            field.set_value(values[field.label])
    next(field for field in ui.text_area if field.label == "Topic").set_value("Google ADK")
    next(button for button in ui.button if button.label == "Generate blog").click()
    ui.run()

    assert not ui.exception
    assert received == [("tavily-test", "gemini-test", "groq-test")]


def test_workflow_resume_images_zip_and_ui(monkeypatch, tmp_path):
    import writing
    from streamlit.testing.v1 import AppTest
    here = Path(__file__).parent
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TAVILY_API_KEY", "t")
    counts, state = {}, {"fail": True}

    def flaky(schema, system, human, max_tokens=0):
        if schema is None:
            title = "Core" if "Section: Core" in human else "Intro"
            counts[title] = counts.get(title, 0) + 1
            if title == "Core" and state["fail"]:
                raise model.LLMError("quota")
        return fake_llm(schema, system, human)

    for module in (research, writing, validate, images):
        monkeypatch.setattr(module, "generate", flaky)
    monkeypatch.setattr(research, "_search", lambda q, s: [
        {"url": EVIDENCE[0]["url"], "title": "ADK docs", "content": EVIDENCE[0]["snippet"], "score": 0.9}])
    monkeypatch.setattr(research, "is_reachable", lambda url: True)
    monkeypatch.setattr(images, "find_web_images", lambda q: [
        {"url": "u", "author": "A", "licence": "CC0", "page": "https://commons.wikimedia.org/wiki/File:x"}])
    monkeypatch.setattr(images, "download", lambda url: PNG)

    graph = main.app
    config = {"configurable": {"thread_id": "t1"}}
    inputs = {"topic": "Google ADK", "as_of": "2026-12-22", "run_id": "t1", "image_mode": "web"}
    with pytest.raises(model.LLMError):
        graph.invoke(inputs, config)
    state["fail"] = False
    result = graph.invoke(None, config)
    assert counts == {"Intro": 1, "Core": 2}          # finished section was not rewritten
    assert result["final"].count("## Intro") == 1
    assert Path(result["saved_path"]).read_text() == result["final"]

    import frontend  # noqa: F401  (runs once in bare mode)
    files = frontend.article_images(result["final"])
    archive = zipfile.ZipFile(BytesIO(frontend.bundle_zip(files, result["final"], "adk.md")))
    assert archive.namelist() == ["adk.md", files[0].as_posix()]

    ui = AppTest.from_file(str(here / "frontend.py"), default_timeout=30).run()
    assert all(b.label != "Load blog" for b in ui.button)
    ui.session_state["history"] = {Path(result["saved_path"])}
    ui.run()
    next(b for b in ui.button if b.label == "Load blog").click().run()
    assert not ui.exception and not ui.warning


def test_image_bytes_are_checked():
    assert images.image_extension(PNG) == ".png"
    assert images.image_extension(b"<html>") is None
    assert images.is_valid_image(PNG) and not images.is_valid_image(PNG[:20])
