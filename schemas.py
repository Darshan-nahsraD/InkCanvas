from __future__ import annotations

import operator
from typing import Annotated, List, Literal, TypedDict

from pydantic import BaseModel, Field


class RouterDecision(BaseModel):
    subject: str = Field(description="Topic with abbreviations expanded, e.g. 'Google Agent Development Kit (ADK)'")
    mode: Literal["closed_book", "hybrid", "open_book"]
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"]
    queries: List[str] = Field(default_factory=list)


class Task(BaseModel):
    id: int
    title: str
    goal: str
    bullets: List[str] = Field(min_length=1)
    target_words: int = 250
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: str = "explainer"
    tasks: List[Task] = Field(min_length=1)


class UnsupportedClaims(BaseModel):
    unsupported: List[int] = Field(default_factory=list)


class ImageSpec(BaseModel):
    heading: str = Field(description="Exact section heading the image belongs to")
    query: str = Field(description="2-4 word image search query")
    alt: str
    caption: str
    prompt: str = Field(description="Prompt for an image generator")


class ImagePlan(BaseModel):
    images: List[ImageSpec] = Field(default_factory=list)


class State(TypedDict, total=False):
    topic: str
    as_of: str
    run_id: str
    image_mode: str            # "web", "gemini" or "none"
    always_cite: bool

    subject: str
    mode: str
    blog_kind: str
    needs_research: bool
    queries: List[str]
    recency_days: int
    evidence: List[dict]       # id, title, url, snippet, published_at, source
    plan: dict

    sections: Annotated[List[tuple], operator.add]
    merged_md: str
    notices: Annotated[List[str], operator.add]
    images: List[str]
    final: str
    saved_path: str
