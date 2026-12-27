"""Pipeline: orchestrate the agents. Agents never call each other directly."""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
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
from .agents.market_state import (
    collect_popularity_signals,
    market_evidence_items,
    market_state,
)
from .agents.source_checker import check_source
from .mailer import (
    SendFn,
    build_message,
    format_dry_run_email,
    log_blocked,
    log_dry_run,
    log_sent,
    send_smtp,
)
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


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def golden_examples_path() -> Path:
    return project_root() / "eval" / "golden_examples.json"


MARKET_STATE_EVAL_REPORT = "out/market-state-eval-report.json"


def market_state_eval_report_path() -> Path:
    """Where a market-state evaluation report is written for diagnosis."""
    return project_root() / MARKET_STATE_EVAL_REPORT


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


def briefing_for_evaluation(briefing: Briefing) -> Briefing:
    """Market-state RAGAS context is market evidence, not daily news."""
    if briefing.kind != "market-state":
        return briefing
    cited = {claim.citation_url for claim in briefing.claims if claim.citation_url}
    items = market_evidence_items(briefing.items, cited_urls=cited)
    return Briefing(
        topic=briefing.topic,
        kind=briefing.kind,
        items=items,
        claims=list(briefing.claims),
        body=briefing.body,
    )


def evaluation_reference(briefing: Briefing) -> str:
    """Daily RAGAS uses the golden briefing. Market-state uses its own claims."""
    if briefing.kind == "market-state":
        return "\n".join(claim.text for claim in briefing.claims if claim.text)
    return load_golden_reference()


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
    evaluated = briefing_for_evaluation(briefing)
    attach_cached_source_texts(
        evaluated,
        cache_dir=cache_dir,
        fetch_missing=fetch_missing,
        fetch=fetch,
    )
    result = evaluator.evaluate_with_report(
        evaluated,
        reference=evaluation_reference(evaluated),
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


def _score_passes(value: float) -> bool:
    """RAGAS pass mark is 1.0. Near-1 averages still count as a full pass."""
    number = float(value)
    return number >= 1.0 or math.isclose(number, 1.0, rel_tol=0.0, abs_tol=1e-9)


def evaluation_passed(scores: dict[str, float]) -> bool:
    """Send only when faithfulness, precision, and recall all pass."""
    if not _score_passes(float(scores.get("faithfulness_offline", 0.0))):
        return False
    for name in ("faithfulness", "context_precision", "context_recall"):
        if name in scores and not _score_passes(float(scores[name])):
            return False
    return True


def is_sunday(now: datetime | None = None) -> bool:
    """Market-state email goes out on Sunday, regardless of news."""
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    return current.astimezone(UTC).weekday() == 6


def _run_date(now: datetime | None) -> str:
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    return current.astimezone(UTC).date().isoformat()


def deliver_briefing(
    briefing: Briefing,
    *,
    dry_run: bool = False,
    now: datetime | None = None,
    send: SendFn | None = None,
    cache_dir: Path | None = None,
    fetch_missing: bool | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate, then send or print. Failed evaluation blocks sending."""
    date = _run_date(now)
    item_count = len(briefing.items)
    scores = run_evaluation(
        briefing,
        dry_run=dry_run,
        report_path=report_path,
        cache_dir=cache_dir,
        fetch_missing=(not dry_run) if fetch_missing is None else fetch_missing,
    )
    result: dict[str, Any] = {
        "kind": briefing.kind,
        "date": date,
        "item_count": item_count,
        "scores": scores,
        "sent": False,
        "blocked": False,
        "dry_run": dry_run,
        "briefing": briefing,
    }
    if report_path is not None:
        result["report_path"] = str(report_path)
    if not evaluation_passed(scores):
        market_state_blocked = briefing.kind == "market-state"
        log_blocked(
            kind=briefing.kind,
            date=date,
            item_count=item_count,
            reason="evaluation_failed",
            scores=scores if market_state_blocked else None,
            report=MARKET_STATE_EVAL_REPORT if market_state_blocked else None,
        )
        result["blocked"] = True
        return result
    if dry_run:
        print(format_dry_run_email(briefing), end="")
        log_dry_run(kind=briefing.kind, date=date, item_count=item_count)
        return result
    message = build_message(briefing)
    (send or send_smtp)(message)
    log_sent(kind=briefing.kind, date=date, item_count=item_count)
    result["sent"] = True
    return result


def run_daily(
    items: list[Item] | None = None,
    *,
    dry_run: bool = False,
    now: datetime | None = None,
    send: SendFn | None = None,
    cache_dir: Path | None = None,
    fetch_missing: bool | None = None,
) -> list[dict[str, Any]]:
    """Daily check: briefing or quiet-day email. Sunday also sends market-state."""
    collected = items
    if dry_run and collected is None:
        collected = load_sample_items()
    briefing = daily_briefing(collected, dry_run=dry_run)
    results = [
        deliver_briefing(
            briefing,
            dry_run=dry_run,
            now=now,
            send=send,
            cache_dir=cache_dir,
            fetch_missing=fetch_missing,
        )
    ]
    if is_sunday(now):
        results.append(
            run_market_state(
                dry_run=dry_run,
                now=now,
                send=send,
                cache_dir=cache_dir,
                fetch_missing=fetch_missing,
            )
        )
    return results


def run_market_state(
    items: list[Item] | None = None,
    *,
    dry_run: bool = False,
    now: datetime | None = None,
    send: SendFn | None = None,
    cache_dir: Path | None = None,
    fetch_missing: bool | None = None,
) -> dict[str, Any]:
    """Build and deliver the weekly market-state email."""
    briefing = weekly_market_state(
        items,
        dry_run=dry_run,
        now=now,
        cache_dir=cache_dir,
    )
    return deliver_briefing(
        briefing,
        dry_run=dry_run,
        now=now,
        send=send,
        cache_dir=cache_dir,
        fetch_missing=fetch_missing,
        report_path=market_state_eval_report_path(),
    )


def market_state_email_for_sunday(
    *,
    now: datetime,
    dry_run: bool = True,
) -> Briefing | None:
    """Build the Sunday market-state email. Other weekdays return None."""
    if not is_sunday(now):
        return None
    return weekly_market_state(dry_run=dry_run, now=now)
