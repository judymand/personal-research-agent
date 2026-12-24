"""Personal research agent — daily briefings, weekly market state."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Source:
    url: str
    title: str
    tier: int = 2
    tier_reason: str = ""


@dataclass
class Item:
    id: str
    title: str
    url: str
    published: datetime | None = None
    summary: str = ""
    body: str = ""
    source_tier: int = 2


@dataclass
class PopularitySignal:
    """GitHub, survey, report, or download stats. Never a lone blog post."""

    name: str
    kind: str  # "github" | "survey" | "report" | "downloads" | "guide"
    url: str
    summary: str
    stars: int | None = None


@dataclass
class Claim:
    text: str
    citation_url: str
    section: str = ""


@dataclass
class Briefing:
    topic: str
    kind: str  # "daily" | "no-news" | "market-state"
    items: list[Item] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    body: str = ""
