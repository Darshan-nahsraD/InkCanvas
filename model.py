"""LLM access: Gemini first, Groq second, with bounded retries and token budgets."""
from __future__ import annotations

import json
import logging
import os
import re
from time import monotonic, sleep

from credentials import visitor
from google import genai
from google.genai import types
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq


logger = logging.getLogger(__name__)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_TPM = 8000
GROQ_LIMIT = 7600          # input + output per request, with a safety margin
GEMINI_GAP = 4.0           # seconds between calls (about 15 requests per minute)
MAX_ATTEMPTS = 3
MAX_WAIT = 65.0


class LLMError(RuntimeError):
    """Both providers failed. The message is safe to show in the UI."""


def estimate_tokens(text: str) -> int:
    """Deliberately high estimate: about 3 bytes per token."""
    return len(text.encode("utf-8")) // 3 + 1


def trim_to_tokens(text: str, tokens: int) -> str:
    return text.encode("utf-8")[: max(tokens, 0) * 3].decode("utf-8", "ignore")


def _gemini_client():
    key = visitor.get().gemini
    if not key:
        return None
    options = types.HttpOptions(timeout=60000, retry_options=types.HttpRetryOptions(attempts=1))
    return genai.Client(api_key=key, vertexai=False, http_options=options)


def _groq_client(max_tokens: int):
    return ChatGroq(api_key=visitor.get().groq, model=GROQ_MODEL, max_tokens=max_tokens, reasoning_effort="low",
                    timeout=60, max_retries=0)


def _call_gemini(system: str, human: str, schema, max_tokens: int) -> str:
    sleep(max(0.0, visitor.get().last_gemini + GEMINI_GAP - monotonic()))
    visitor.get().last_gemini = monotonic()
    config = types.GenerateContentConfig(system_instruction=system, max_output_tokens=max_tokens * 2)
    if schema:
        config.response_mime_type = "application/json"
        config.response_json_schema = schema.model_json_schema()
    client = _gemini_client()
    return client.models.generate_content(model=GEMINI_MODEL, contents=human, config=config).text


def _reserve_groq_tokens(tokens: int) -> None:
    """Wait until this request fits inside the rolling one-minute window."""
    while True:
        now = monotonic()
        while visitor.get().groq_usage and now - visitor.get().groq_usage[0][0] >= 60:
            visitor.get().groq_usage.popleft()
        if not visitor.get().groq_usage or sum(t for _, t in visitor.get().groq_usage) + tokens <= GROQ_TPM:
            visitor.get().groq_usage.append((now, tokens))
            return
        sleep(60 - (now - visitor.get().groq_usage[0][0]) + 0.5)


def _call_groq(system: str, human: str, schema, max_tokens: int) -> str:
    if schema:
        # JSON mode never registers tools, so the "tool not registered" 400 cannot occur.
        system += "\nReply with ONE JSON object matching this JSON schema:\n" + json.dumps(
            schema.model_json_schema(), separators=(",", ":"))
    room = GROQ_LIMIT - max_tokens - estimate_tokens(system)
    if estimate_tokens(human) > room:
        logger.warning("Context trimmed to fit Groq's per-request limit.")
        human = trim_to_tokens(human, room)
    _reserve_groq_tokens(estimate_tokens(system + human) + max_tokens)
    llm = _groq_client(max_tokens)
    if schema:
        llm = llm.bind(response_format={"type": "json_object"})
    return llm.invoke([SystemMessage(content=system), HumanMessage(content=human)]).content


def _status(error: Exception):
    return getattr(error, "status_code", None) or getattr(error, "code", None)


def _retry_delay(error: Exception, attempt: int) -> float:
    response = getattr(error, "response", None)
    header = (getattr(response, "headers", None) or {}).get("retry-after", "")
    if re.fullmatch(r"\d+(\.\d+)?", header):
        return float(header)
    text = str(error)
    if re.search(r"PerDay|per day|\bTPD\b|\bRPD\b|limit: 0\b", text):
        return float("inf")
    match = re.search(r"(?:try again|retry) in (?:(\d+)m)?(\d+(?:\.\d+)?)(ms|s)", text, re.I)
    if match:
        seconds = float(match[2]) / (1000 if match[3] == "ms" else 1)
        return int(match[1] or 0) * 60 + seconds
    return 5.0 * 2 ** attempt


def _is_temporary(error: Exception) -> bool:
    status = _status(error)
    if isinstance(status, int):
        return status in (408, 429) or status >= 500
    name = type(error).__name__
    return "Connect" in name or "Timeout" in name or "Network" in name


def _ask(provider: str, system: str, human: str, schema, max_tokens: int):
    """One provider, at most MAX_ATTEMPTS tries. Never loops forever."""
    call = _call_gemini if provider == "gemini" else _call_groq
    with visitor.get().locks[provider]:
        if monotonic() < visitor.get().blocked_until[provider]:
            raise LLMError(f"{provider} quota is cooling down")
        for attempt in range(MAX_ATTEMPTS):
            try:
                text = call(system, human, schema, max_tokens)
                if not text:
                    raise ValueError("empty response")
                return schema.model_validate_json(text) if schema else text
            except Exception as error:
                # Catch broadly: SDKs raise different network classes (httpx, httpx2, ...).
                last = attempt == MAX_ATTEMPTS - 1
                if _is_temporary(error):
                    delay = _retry_delay(error, attempt)
                    if delay > MAX_WAIT:
                        visitor.get().blocked_until[provider] = monotonic() + min(delay, 3600)
                    elif not last:
                        sleep(delay + 1)
                        continue
                elif isinstance(error, ValueError) and not last:   # invalid or empty output
                    continue
                reason = _status(error) or type(error).__name__
                logger.warning("%s failed (%s)", provider, reason)
                raise LLMError(f"{provider} failed ({reason})") from error


def generate(schema, system: str, human: str, max_tokens: int = 2000):
    """Return a validated `schema` object, or plain text when schema is None."""
    providers = []
    if visitor.get().gemini:
        providers.append("gemini")
    if visitor.get().groq:
        providers.append("groq")
    if not providers:
        raise LLMError("No LLM key found. Enter a Gemini or Groq key in the sidebar.")
    failures = []
    for provider in providers:
        try:
            return _ask(provider, system, human, schema, max_tokens)
        except LLMError as error:
            failures.append(str(error))
    raise LLMError("; ".join(failures) + ". Check your connection or quota, then press Resume.")


def _safe_provider_error(error: Exception) -> str:
    detail = str(error)
    for key in (visitor.get().tavily, visitor.get().gemini, visitor.get().groq):
        if key:
            detail = detail.replace(key, "[redacted]")
    detail = re.sub(r"(?i)(?:AIza|gsk_|tvly-)[a-z0-9_-]{10,}", "[redacted]", detail)
    detail = re.sub(
        r"(?i)(api[_ -]?key|authorization|bearer)\s*[:=]\s*['\"]?[^\s,;'\"]+",
        r"\1=[redacted]", detail)
    detail = " ".join(detail.split())
    return detail[:180] or type(error).__name__


def check_provider(provider: str) -> None:
    """Make a minimal live request to one explicitly selected LLM provider."""
    if provider not in ("gemini", "groq"):
        raise ValueError(f"Unknown LLM provider: {provider}")
    if not getattr(visitor.get(), provider):
        raise LLMError(f"No {provider} key was entered.")
    try:
        _ask(provider, "Reply with only OK.", "OK", None, 128)
    except LLMError as error:
        if error.__cause__:
            raise LLMError(f"{error}: {_safe_provider_error(error.__cause__)}") from None
        raise
