"""Pipeline: orchestrate the agents. Agents never call each other directly."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from .agents import evaluator, summarizer
from .agents.collector import (
    FetchFn,
    collect,
    deduplicate,
    default_cache_dir,
    fetch_cached,
    load_market_state_window_hours,
    load_max_items,
    load_window_hours,
    read_cached_body,
)
from .agents.market_state import collect_popularity_signals, market_state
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
            body=str(e.get("body") or e.get("summary") or ""),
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
    market_state_window: bool = False,
    now: datetime | None = None,
    cache_dir: Path | None = None,
    feeds: list[str] | None = None,
    fetch: FetchFn | None = None,
) -> list[Item]:
    """Collect items, then apply source tiers. Agents stay independent."""
    if market_state_window:
        hours = load_market_state_window_hours()
    else:
        hours = load_window_hours(weekly=weekly)
    items = collect(
        window_hours=hours,
        weekly=weekly or market_state_window,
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


def weekly_market_state(
    items: list[Item] | None = None,
    *,
    dry_run: bool = False,
    now: datetime | None = None,
    cache_dir: Path | None = None,
    feeds: list[str] | None = None,
    fetch: FetchFn | None = None,
) -> Briefing:
    """Sunday morning, regardless of news. Agents stay independent."""
    if dry_run:
        golden = load_golden_examples()
        return market_state(TOPIC, dry_run=True, golden=golden)
    collected = (
        deduplicate(items)
        if items is not None
        else collect_for_window(
            market_state_window=True,
            now=now,
            cache_dir=cache_dir,
            feeds=feeds,
            fetch=fetch,
        )
    )
    signals = collect_popularity_signals(cache_dir=cache_dir, fetch=fetch)
    return market_state(TOPIC, collected, signals, dry_run=False)


def attach_cached_source_texts(
    briefing: Briefing,
    *,
    cache_dir: Path | None = None,
    fetch_missing: bool = False,
    fetch: FetchFn | None = None,
) -> Briefing:
    """Fill item.body from data/cache/, fetching the article page when asked."""
    directory = cache_dir or default_cache_dir()
    for item in briefing.items:
        raw = read_cached_body(item.url, directory)
        if not raw and fetch_missing and item.url:
            try:
                raw = fetch_cached(item.url, cache_dir=directory, fetch=fetch)
            except (httpx.HTTPError, OSError, ValueError):
                raw = None
        if not raw:
            raw = item.body or item.summary
        item.body = raw or ""
    return briefing


def run_evaluation(
    briefing: Briefing,
    *,
    dry_run: bool = False,
    report_path: Path | None = None,
    cache_dir: Path | None = None,
    fetch_missing: bool = False,
    fetch: FetchFn | None = None,
) -> dict[str, float]:
    attach_cached_source_texts(
        briefing,
        cache_dir=cache_dir,
        fetch_missing=fetch_missing,
        fetch=fetch,
    )
    result = evaluator.evaluate_with_report(
        briefing,
        reference=load_golden_reference(),
        dry_run=dry_run,
    )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(
                {
                    **result["scores"],
                    "statements": result["statements"],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
    return result["scores"]
