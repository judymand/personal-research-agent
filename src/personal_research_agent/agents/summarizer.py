"""Summarizer agent: keep only the essentials, one citation per claim."""

from __future__ import annotations

from ..models import Briefing, Claim, Item


def summarize(topic: str, items: list[Item], *, max_items: int = 8) -> Briefing:
    """Build a briefing from items. No claim without a cited source."""
    kept = items[:max_items]
    claims = [
        Claim(text=item.title, citation_url=item.url)
        for item in kept
        if item.url
    ]
    lines = [f"- {item.title} [{item.url}]" for item in kept]
    return Briefing(
        topic=topic,
        kind="daily",
        items=kept,
        claims=claims,
        body="\n".join(lines),
    )


def no_news_briefing(topic: str) -> Briefing:
    """Quiet day: say so briefly. Never invent news to fill a briefing."""
    return Briefing(
        topic=topic,
        kind="no-news",
        body="No relevant news found in the last 24 hours.",
    )
