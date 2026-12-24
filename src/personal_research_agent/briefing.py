"""Render a briefing as a plain-text email body."""

from __future__ import annotations

from .models import Briefing


def render(briefing: Briefing) -> str:
    if briefing.kind == "no-news":
        return f"{briefing.topic}\n\nNo relevant news found in the last 24 hours.\n"
    if briefing.kind == "market-state":
        body = briefing.body.strip()
        if body.startswith("Market state"):
            return body + "\n"
        return f"Market state — {briefing.topic}\n\n{body}\n"
    lines = [f"Daily briefing — {briefing.topic}", ""]
    lines.extend(f"- {claim.text} [{claim.citation_url}]" for claim in briefing.claims)
    return "\n".join(lines) + "\n"
