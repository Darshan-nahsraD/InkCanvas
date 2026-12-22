"""Web helpers: safe URL requests, authority ranking and date parsing."""
from __future__ import annotations

import ipaddress
import socket
from datetime import date
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin, urlparse

import requests

HEADERS = {"User-Agent": "BlogWritingAgent/1.0 (student project; python-requests)"}
FAKE_HOSTS = ("example.com", "example.org", "example.net", "localhost", "yourdomain.com", "placeholder.com")
FAKE_ENDINGS = (".example", ".test", ".invalid", ".local", ".localhost")
AUTHORITATIVE = ("arxiv.org", "aclanthology.org", "openreview.net", "nature.com", "ieee.org", "acm.org",
                 "github.com", "github.io", "python.org", "pytorch.org", "tensorflow.org", "huggingface.co",
                 "developers.googleblog.com", "cloud.google.com", "ai.google.dev", "research.google",
                 "openai.com", "anthropic.com", "microsoft.com", "readthedocs.io", "wikipedia.org")


def host_of(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def _matches(host: str, domains) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def is_placeholder(url: str) -> bool:
    host = host_of(url)
    return (urlparse(url).scheme not in ("http", "https") or "." not in host
            or _matches(host, FAKE_HOSTS) or host.endswith(FAKE_ENDINGS))


def authority(url: str) -> int:
    host = host_of(url)
    official = host.startswith(("docs.", "developer.", "developers.")) or host.endswith((".edu", ".gov", ".ac.in"))
    return 1 if official or _matches(host, AUTHORITATIVE) else 0


def _is_public(host: str) -> bool:
    try:
        return all(ipaddress.ip_address(info[4][0]).is_global for info in socket.getaddrinfo(host, None))
    except (OSError, ValueError):
        return False


def safe_get(url: str, timeout: int = 8):
    """Streaming GET that checks every redirect hop. Returns None if unsafe or unreachable."""
    for _ in range(5):
        if is_placeholder(url) or not _is_public(host_of(url)):
            return None
        try:
            response = requests.get(url, headers=HEADERS, timeout=timeout, stream=True, allow_redirects=False)
        except requests.RequestException:
            return None
        if response.status_code in (301, 302, 303, 307, 308) and response.headers.get("location"):
            url = urljoin(url, response.headers["location"])
            response.close()
            continue
        return response
    return None


def is_reachable(url: str) -> bool:
    response = safe_get(url)
    if response is None:
        return False
    response.close()
    # 401/403/429 mean the page exists but refuses automated requests.
    return response.status_code < 400 or response.status_code in (401, 403, 429)


def parse_date(value) -> date | None:
    """Tavily returns ISO dates or RFC dates such as 'Tue, 15 Dec 2026 10:00:00 GMT'."""
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        try:
            return parsedate_to_datetime(str(value)).date()
        except (TypeError, ValueError):
            return None
