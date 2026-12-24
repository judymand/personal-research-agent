"""Weekly market-state email: what is most used today."""

from __future__ import annotations

from ..models import Briefing


def market_state(topic: str) -> Briefing:
    """Template for the Sunday market-state email.

    The Cursor agent fills this in from popularity signals
    (GitHub trends, surveys, reports) — see docs/prompts/04-market-state.md.
    Popularity claims need a non-blog source; a single blog post is not enough.
    """
    body = (
        "Market state — LLM agents in production\n"
        "Standard today: (fill in from sources)\n"
        "When it does not fit: (fill in)\n"
        "Challenger to watch: (fill in)\n"
    )
    return Briefing(topic=topic, kind="market-state", body=body)
