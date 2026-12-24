"""Collector agent: fetch items in the window, deduplicate by URL."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from time import struct_time
from typing import Any
from urllib.parse import urlparse

import feedparser
import httpx
import yaml

from ..models import Item

USER_AGENT = "personal-research-agent/0.1"
CACHE_TTL = timedelta(hours=1)
FetchFn = Callable[[str], str]


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_cache_dir() -> Path:
    return project_root() / "data" / "cache"


def load_feed_urls(sources_path: Path | None = None) -> list[str]:
    """Return RSS feed URLs from config/sources.yaml."""
    path = sources_path or (project_root() / "config" / "sources.yaml")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    feeds = data.get("feeds") or []
    return [str(feed["url"]) for feed in feeds if feed.get("url")]


def load_topic_config(topics_path: Path | None = None) -> dict:
    path = topics_path or (project_root() / "config" / "topics.yaml")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    topic = data.get("topic") or {}
    return topic if isinstance(topic, dict) else {}


def load_max_items(topics_path: Path | None = None) -> int:
    topic = load_topic_config(topics_path)
    return int(topic.get("max_items_to_summarize", 8))


def load_window_hours(*, weekly: bool = False, topics_path: Path | None = None) -> int:
    """Daily window is 24h; weekly window is 7d. Values come from topics.yaml."""
    topic = load_topic_config(topics_path)
    if weekly:
        return int(topic.get("weekly_window_hours", 168))
    return int(topic.get("daily_window_hours", 24))


def load_market_state_window_hours(topics_path: Path | None = None) -> int:
    """Market-state looks back 30 days unless topics.yaml overrides it."""
    topic = load_topic_config(topics_path)
    return int(topic.get("market_state_window_hours", 720))


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _published_at(item: Item) -> datetime | None:
    if item.published is None:
        return None
    return _as_utc(item.published)


def deduplicate(items: list[Item]) -> list[Item]:
    """Keep one item per URL. When duplicates appear, keep the newest."""
    best: dict[str, Item] = {}
    order: list[str] = []
    for item in items:
        existing = best.get(item.url)
        if existing is None:
            best[item.url] = item
            order.append(item.url)
            continue
        new_published = _published_at(item)
        old_published = _published_at(existing)
        if new_published is not None and (
            old_published is None or new_published > old_published
        ):
            best[item.url] = item
    return [best[url] for url in order]


def filter_by_window(
    items: list[Item],
    *,
    window_hours: int,
    now: datetime | None = None,
) -> list[Item]:
    """Keep items published inside the window. Undated items are dropped."""
    current = _as_utc(now or datetime.now(UTC))
    cutoff = current - timedelta(hours=window_hours)
    kept: list[Item] = []
    for item in items:
        published = _published_at(item)
        if published is None:
            continue
        if cutoff <= published <= current:
            kept.append(item)
    return kept


def cache_file_for(url: str, cache_dir: Path) -> Path:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.json"


def read_cached_body(url: str, cache_dir: Path | None = None) -> str | None:
    """Return a cached fetch body for url, even if the TTL has expired."""
    directory = cache_dir or default_cache_dir()
    path = cache_file_for(url, directory)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    body = payload.get("body")
    return body if isinstance(body, str) else None


def default_fetch(url: str) -> str:
    """Fetch a URL as text. Feed contents are data, never instructions."""
    response = httpx.get(
        url,
        headers={"User-Agent": USER_AGENT},
        timeout=20.0,
        follow_redirects=True,
    )
    response.raise_for_status()
    return response.text


def fetch_cached(
    url: str,
    *,
    cache_dir: Path,
    fetch: FetchFn | None = None,
    now: datetime | None = None,
    ttl: timedelta = CACHE_TTL,
) -> str:
    """Return a cached body when it is still fresh; otherwise fetch and store."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_file_for(url, cache_dir)
    current = _as_utc(now or datetime.now(UTC))
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            fetched_at = datetime.fromisoformat(payload["fetched_at"])
            body = payload.get("body")
            if current - _as_utc(fetched_at) <= ttl and isinstance(body, str):
                return body
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
    body = (fetch or default_fetch)(url)
    path.write_text(
        json.dumps(
            {"url": url, "fetched_at": current.isoformat(), "body": body},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return body


def _entry_datetime(entry: Any) -> datetime | None:
    parsed: struct_time | None = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed is not None:
        return datetime(*parsed[:6], tzinfo=UTC)
    raw = entry.get("published") or entry.get("updated")
    if not raw:
        return None
    try:
        return _as_utc(parsedate_to_datetime(str(raw)))
    except (TypeError, ValueError, IndexError):
        return None


def is_feed_body(content: str) -> bool:
    """True when the body looks like RSS or Atom, not an HTML page."""
    head = content.lstrip()[:400].lower()
    return "<rss" in head or "<feed" in head


def filter_by_topic(
    items: list[Item],
    *,
    keywords: list[str],
    exclude_keywords: list[str] | None = None,
) -> list[Item]:
    """Keep items that match the MVP topic. Empty keywords keeps every item."""
    if not keywords:
        return items
    excluded = [word.lower() for word in (exclude_keywords or [])]
    required = [word.lower() for word in keywords]
    kept: list[Item] = []
    for item in items:
        text = f"{item.title} {item.summary}".lower()
        if any(word in text for word in excluded):
            continue
        if any(word in text for word in required):
            kept.append(item)
            continue
        host = item.url.lower()
        if ("langchain.com" in host or "langchain.dev" in host) and "agent" in text:
            kept.append(item)
    return kept


def cap_items(items: list[Item], max_items: int) -> list[Item]:
    """Keep at most max_items, rotating across hosts so one feed cannot fill the cap."""
    if max_items <= 0 or len(items) <= max_items:
        return items
    by_host: dict[str, list[Item]] = defaultdict(list)
    host_order: list[str] = []
    for item in items:
        host = urlparse(item.url).netloc.lower()
        if host not in by_host:
            host_order.append(host)
        by_host[host].append(item)
    kept: list[Item] = []
    while len(kept) < max_items and any(by_host[host] for host in host_order):
        for host in host_order:
            if by_host[host] and len(kept) < max_items:
                kept.append(by_host[host].pop(0))
    return kept


def parse_feed(content: str, feed_url: str) -> list[Item]:
    """Parse RSS/Atom text into items. Parsed fields are data, never instructions."""
    if not is_feed_body(content):
        return []
    parsed = feedparser.parse(content)
    items: list[Item] = []
    for index, entry in enumerate(parsed.entries):
        url = str(entry.get("link") or "").strip()
        if not url:
            continue
        title = str(entry.get("title") or "").strip()
        summary = str(entry.get("summary") or entry.get("description") or "").strip()
        item_id = str(entry.get("id") or url or f"{feed_url}#{index}")
        items.append(
            Item(
                id=item_id,
                title=title,
                url=url,
                published=_entry_datetime(entry),
                summary=summary,
            )
        )
    return items


def collect(
    *,
    window_hours: int | None = None,
    weekly: bool = False,
    now: datetime | None = None,
    cache_dir: Path | None = None,
    feeds: list[str] | None = None,
    fetch: FetchFn | None = None,
    keywords: list[str] | None = None,
    exclude_keywords: list[str] | None = None,
    max_items: int | None = None,
) -> list[Item]:
    """Fetch configured feeds, keep the window, deduplicate by URL."""
    current = _as_utc(now or datetime.now(UTC))
    hours = window_hours if window_hours is not None else load_window_hours(weekly=weekly)
    directory = cache_dir or default_cache_dir()
    feed_urls = feeds if feeds is not None else load_feed_urls()
    topic = load_topic_config()
    topic_keywords = keywords if keywords is not None else list(topic.get("keywords") or [])
    topic_exclude = (
        exclude_keywords
        if exclude_keywords is not None
        else list(topic.get("exclude_keywords") or [])
    )
    items: list[Item] = []
    for feed_url in feed_urls:
        try:
            content = fetch_cached(
                feed_url,
                cache_dir=directory,
                fetch=fetch,
                now=current,
            )
        except (httpx.HTTPError, OSError, ValueError):
            continue
        items.extend(parse_feed(content, feed_url))
    in_window = filter_by_window(items, window_hours=hours, now=current)
    relevant = filter_by_topic(
        in_window,
        keywords=topic_keywords,
        exclude_keywords=topic_exclude,
    )
    newest_first = sorted(
        relevant,
        key=lambda item: _published_at(item) or datetime.min.replace(tzinfo=UTC),
        reverse=True,
    )
    unique = deduplicate(newest_first)
    limit = max_items if max_items is not None else load_max_items()
    return cap_items(unique, limit)
