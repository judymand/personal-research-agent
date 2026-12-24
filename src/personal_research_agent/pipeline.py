"""Pipeline: orchestrate the agents. Agents never call each other directly."""

from __future__ import annotations

import json
from pathlib import Path

from .agents import evaluator, summarizer
from .agents.collector import deduplicate
from .agents.market_state import market_state
from .models import Briefing, Item

TOPIC = "LLM agents in production"
MIN_ITEMS_FOR_BRIEFING = 2


def load_sample_items() -> list[Item]:
    """Sample items for --dry-run, from eval/golden_examples.json."""
    path = Path(__file__).resolve().parents[2] / "eval" / "golden_examples.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Item(id=e["id"], title=e["title"], url=e["url"]) for e in data["items"]]


def daily_briefing(items: list[Item] | None = None) -> Briefing:
    """Daily run: briefing only when enough relevant items pass."""
    collected = deduplicate(items or [])
    if len(collected) < MIN_ITEMS_FOR_BRIEFING:
        return summarizer.no_news_briefing(TOPIC)
    return summarizer.summarize(TOPIC, collected)


def weekly_market_state() -> Briefing:
    """Sunday morning, regardless of news."""
    return market_state(TOPIC)


def run_evaluation(briefing: Briefing) -> dict[str, float]:
    return evaluator.evaluate(briefing)
