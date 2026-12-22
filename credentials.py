from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock


@dataclass(repr=False)
class Visitor:
    tavily: str
    gemini: str
    groq: str
    locks: dict = field(default_factory=lambda: {"gemini": Lock(), "groq": Lock()})
    blocked_until: dict = field(default_factory=lambda: {"gemini": 0., "groq": 0.})
    groq_usage: deque = field(default_factory=deque)
    last_gemini: float = 0.


visitor = ContextVar("visitor")


@contextmanager
def use_keys(keys):
    token = visitor.set(keys)
    try:
        yield
    finally:
        visitor.reset(token)
