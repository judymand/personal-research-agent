"""Pipeline: orchestrate the agents. Agents never call each other directly."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .agents import evaluator, summarizer
from .agents.collector import (
    FetchFn,
    collect,
    deduplicate,
    load_max_items,
    load_window_hours,
)
from .agents.market_state import market_state
from .agents.source_checker import check_source
from .models import Briefing, Item

TOPIC = "LLM agents in production"
MIN_ITEMS_FOR_BRIEFING = 2
_STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "to",
    "in",
    "on",
    "for",
    "and",
    "or",
    "with",
    "from",
}


def golden_examples_path() -> Path:
    return Path(__file__).resolve().parents[2] / "eval" / "golden_examples.json"


def load_golden_examples() -> dict[str, Any]:
    """Golden items and reference briefing used by --dry-run and evaluate."""
    return json.loads(golden_examples_path().read_text(encoding="utf-8"))


def load_sample_items() -> list[Item]:
    """Sample items for --dry-run, from eval/golden_examples.json."""
    data = load_golden_examples()
    return [
        Item(
            id=e["id"],
            title=e["title"],
            url=e["url"],
            summary=str(e.get("summary") or ""),
        )
        for e in data["items"]
    ]


def load_golden_reference() -> str:
    """Reference answer for RAGAS context precision and recall."""
    data = load_golden_examples()
    claims = data.get("briefing", {}).get("claims") or []
    return "\n".join(str(row["text"]) for row in claims if row.get("text"))


def _host(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


def _title_tokens(title: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", title.lower())
        if token not in _STOPWORDS and len(token) > 2
    }


def titles_confirm(left: str, right: str) -> bool:
    """True when two titles look like the same story."""
    left_tokens = _title_tokens(left)
    right_tokens = _title_tokens(right)
    if not left_tokens or not right_tokens:
        return left.strip().lower() == right.strip().lower() and bool(left.strip())
    overlap = len(left_tokens & right_tokens)
    return overlap >= 2 and overlap / min(len(left_tokens), len(right_tokens)) >= 0.5


def apply_source_policy(items: list[Item]) -> list[Item]:
    """Assign tiers and drop tier-3 items that lack a second independent source."""
    annotated: list[Item] = []
    for item in items:
        source = check_source(item.url, item.title)
        item.source_tier = source.tier
        annotated.append(item)

    kept: list[Item] = []
    for item in annotated:
        if item.source_tier < 3:
            kept.append(item)
            continue
        confirmed = any(
            other.url != item.url
            and _host(other.url) != _host(item.url)
            and titles_confirm(item.title, other.title)
            for other in annotated
        )
        if confirmed:
            kept.append(item)
    return kept


def collect_for_window(
    *,
    weekly: bool = False,
    now: datetime | None = None,
    cache_dir: Path | None = None,
    feeds: list[str] | None = None,
    fetch: FetchFn | None = None,
) -> list[Item]:
    """Collect items, then apply source tiers. Agents stay independent."""
    items = collect(
        window_hours=load_window_hours(weekly=weekly),
        weekly=weekly,
        now=now,
        cache_dir=cache_dir,
        feeds=feeds,
        fetch=fetch,
    )
    return apply_source_policy(items)


def daily_briefing(
    items: list[Item] | None = None,
    *,
    dry_run: bool = False,
) -> Briefing:
    """Daily run: briefing only when enough relevant items pass."""
    collected = deduplicate(items) if items is not None else collect_for_window()
    if len(collected) < MIN_ITEMS_FOR_BRIEFING:
        return summarizer.no_news_briefing(TOPIC)
    return summarizer.summarize(
        TOPIC,
        collected,
        max_items=load_max_items(),
        dry_run=dry_run,
    )


def weekly_market_state() -> Briefing:
    """Sunday morning, regardless of news."""
    return market_state(TOPIC)


def run_evaluation(briefing: Briefing, *, dry_run: bool = False) -> dict[str, float]:
    return evaluator.evaluate(
        briefing,
        reference=load_golden_reference(),
        dry_run=dry_run,
    )
