from datetime import UTC, datetime, timedelta
from pathlib import Path

from personal_research_agent.agents.collector import (
    cap_items,
    collect,
    deduplicate,
    fetch_cached,
    filter_by_window,
)
from personal_research_agent.agents.evaluator import groundedness
from personal_research_agent.agents.source_checker import check_source
from personal_research_agent.agents.summarizer import no_news_briefing, summarize
from personal_research_agent.models import Claim, Item
from personal_research_agent.pipeline import (
    apply_source_policy,
    collect_for_window,
    daily_briefing,
)

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


def _item(
    i: int,
    *,
    url: str | None = None,
    title: str | None = None,
    published: datetime | None = None,
) -> Item:
    return Item(
        id=str(i),
        title=title or f"Item {i}",
        url=url or f"https://example.com/{i}",
        published=published,
    )


def _rss(items: list[tuple[str, str, str]]) -> str:
    entries = []
    for title, url, published in items:
        entries.append(
            "<item>"
            f"<title>{title}</title>"
            f"<link>{url}</link>"
            f"<pubDate>{published}</pubDate>"
            "</item>"
        )
    return (
        '<?xml version="1.0"?><rss version="2.0"><channel>'
        "<title>Test feed</title>"
        + "".join(entries)
        + "</channel></rss>"
    )


def test_deduplicate_by_url():
    items = [_item(1), _item(1), _item(2)]
    assert len(deduplicate(items)) == 2


def test_deduplicate_keeps_newest():
    older = _item(1, published=NOW - timedelta(hours=3), title="Older copy")
    newer = _item(1, published=NOW - timedelta(hours=1), title="Newer copy")
    kept = deduplicate([older, newer])
    assert len(kept) == 1
    assert kept[0].title == "Newer copy"


def test_filter_by_window_keeps_last_24h():
    inside = _item(1, published=NOW - timedelta(hours=2))
    edge = _item(2, published=NOW - timedelta(hours=24))
    outside = _item(3, published=NOW - timedelta(hours=25))
    undated = _item(4)
    kept = filter_by_window(
        [inside, edge, outside, undated],
        window_hours=24,
        now=NOW,
    )
    assert [item.id for item in kept] == ["1", "2"]


def test_filter_by_window_weekly_keeps_last_7d():
    inside = _item(1, published=NOW - timedelta(days=6))
    outside = _item(2, published=NOW - timedelta(days=8))
    kept = filter_by_window([inside, outside], window_hours=168, now=NOW)
    assert [item.id for item in kept] == ["1"]


def test_collect_fetches_feeds_and_filters_window(tmp_path: Path):
    feed_url = "https://example.com/feed.xml"
    body = _rss(
        [
            (
                "Fresh LangGraph agents",
                "https://arxiv.org/abs/1111.1111",
                "Thu, 24 Dec 2026 10:00:00 GMT",
            ),
            (
                "Old LangGraph agents",
                "https://arxiv.org/abs/0000.0000",
                "Mon, 21 Dec 2026 10:00:00 GMT",
            ),
        ]
    )
    calls: list[str] = []

    def fake_fetch(url: str) -> str:
        calls.append(url)
        return body

    items = collect(
        window_hours=24,
        now=NOW,
        cache_dir=tmp_path,
        feeds=[feed_url],
        fetch=fake_fetch,
        keywords=[],
        max_items=8,
    )
    assert calls == [feed_url]
    assert [item.url for item in items] == ["https://arxiv.org/abs/1111.1111"]


def test_collect_deduplicates_across_feeds_keeping_newest(tmp_path: Path):
    shared = "https://arxiv.org/abs/2222.2222"
    feeds = {
        "https://example.com/a.xml": _rss(
            [("Older title", shared, "Thu, 24 Dec 2026 08:00:00 GMT")]
        ),
        "https://example.com/b.xml": _rss(
            [("Newer title", shared, "Thu, 24 Dec 2026 11:00:00 GMT")]
        ),
    }

    items = collect(
        window_hours=24,
        now=NOW,
        cache_dir=tmp_path,
        feeds=list(feeds),
        fetch=feeds.get,
        keywords=[],
        max_items=8,
    )
    assert len(items) == 1
    assert items[0].title == "Newer title"


def test_fetch_cached_reuses_fresh_body(tmp_path: Path):
    calls = {"n": 0}

    def fake_fetch(url: str) -> str:
        calls["n"] += 1
        return f"body-for-{url}"

    first = fetch_cached(
        "https://example.com/feed.xml",
        cache_dir=tmp_path,
        fetch=fake_fetch,
        now=NOW,
    )
    second = fetch_cached(
        "https://example.com/feed.xml",
        cache_dir=tmp_path,
        fetch=fake_fetch,
        now=NOW + timedelta(minutes=10),
    )
    assert first == second == "body-for-https://example.com/feed.xml"
    assert calls["n"] == 1
    assert list(tmp_path.glob("*.json"))


def test_tier3_dropped_without_second_source():
    lone = _item(
        1,
        url="https://unknown-blog.example/agents",
        title="LangGraph agents in production",
        published=NOW,
    )
    trusted = _item(
        2,
        url="https://arxiv.org/abs/3333.3333",
        title="Unrelated retrieval paper",
        published=NOW,
    )
    kept = apply_source_policy([lone, trusted])
    assert [item.url for item in kept] == [trusted.url]
    assert kept[0].source_tier == 1


def test_tier3_kept_when_independent_source_confirms():
    blog = _item(
        1,
        url="https://unknown-blog.example/agents",
        title="LangGraph agents in production",
        published=NOW,
    )
    paper = _item(
        2,
        url="https://arxiv.org/abs/4444.4444",
        title="LangGraph agents in production systems",
        published=NOW,
    )
    kept = apply_source_policy([blog, paper])
    urls = {item.url for item in kept}
    assert blog.url in urls
    assert paper.url in urls
    assert next(item.source_tier for item in kept if item.url == blog.url) == 3


def test_collect_for_window_applies_source_policy(tmp_path: Path):
    feed_url = "https://example.com/feed.xml"
    body = _rss(
        [
            (
                "LangGraph agents in production",
                "https://unknown-blog.example/post",
                "Thu, 24 Dec 2026 10:00:00 GMT",
            ),
            (
                "LangGraph agents in production systems",
                "https://arxiv.org/abs/5555.5555",
                "Thu, 24 Dec 2026 09:00:00 GMT",
            ),
            (
                "Solitary rumour about agents",
                "https://another-blog.example/rumour",
                "Thu, 24 Dec 2026 08:00:00 GMT",
            ),
        ]
    )

    items = collect_for_window(
        now=NOW,
        cache_dir=tmp_path,
        feeds=[feed_url],
        fetch=lambda _url: body,
    )
    urls = {item.url for item in items}
    assert "https://unknown-blog.example/post" in urls
    assert "https://arxiv.org/abs/5555.5555" in urls
    assert "https://another-blog.example/rumour" not in urls


def test_quiet_day_is_no_news_not_invented():
    briefing = daily_briefing([_item(1)])
    assert briefing.kind == "no-news"
    assert "No relevant news" in briefing.body


def test_summarize_cites_every_claim():
    briefing = summarize(
        "LLM agents in production",
        [_item(1), _item(2)],
        dry_run=True,
    )
    assert briefing.claims
    assert groundedness(briefing) == 1.0


def test_uncited_claim_fails_groundedness():
    briefing = summarize("LLM agents in production", [_item(1)], dry_run=True)
    briefing.claims.append(Claim(text="invented", citation_url="https://example.com/999"))
    assert groundedness(briefing) < 1.0


def test_no_news_briefing_passes():
    assert groundedness(no_news_briefing("LLM agents in production")) == 1.0


def test_html_feed_body_is_ignored(tmp_path: Path):
    items = collect(
        window_hours=24,
        now=NOW,
        cache_dir=tmp_path,
        feeds=["https://example.com/blog"],
        fetch=lambda _url: "<!DOCTYPE html><html><body>not a feed</body></html>",
        keywords=[],
        max_items=8,
    )
    assert items == []


def test_topic_filter_keeps_langchain_agent_posts(tmp_path: Path):
    feed_url = "https://www.langchain.com/blog/rss.xml"
    body = _rss(
        [
            (
                "Everything You Need to Take an Agent to Production",
                "https://www.langchain.com/blog/agent-to-production",
                "Thu, 24 Dec 2026 10:00:00 GMT",
            ),
            (
                "Company offsite photos",
                "https://www.langchain.com/blog/offsite",
                "Thu, 24 Dec 2026 09:00:00 GMT",
            ),
        ]
    )
    items = collect(
        window_hours=24,
        now=NOW,
        cache_dir=tmp_path,
        feeds=[feed_url],
        fetch=lambda _url: body,
        keywords=["LangGraph"],
        max_items=8,
    )
    assert [item.url for item in items] == [
        "https://www.langchain.com/blog/agent-to-production"
    ]


def test_cap_items_rotates_across_hosts():
    items = [
        _item(1, url="https://arxiv.org/abs/1"),
        _item(2, url="https://arxiv.org/abs/2"),
        _item(3, url="https://arxiv.org/abs/3"),
        _item(4, url="https://www.langchain.com/blog/a"),
        _item(5, url="https://www.langchain.com/blog/b"),
    ]
    kept = cap_items(items, max_items=3)
    hosts = [item.url.split("/")[2] for item in kept]
    assert hosts == ["arxiv.org", "www.langchain.com", "arxiv.org"]


def test_source_checker_tiers():
    assert check_source("https://arxiv.org/abs/1234").tier == 1
    assert check_source("https://www.langchain.com/blog/agent-to-production").tier == 1
    assert check_source("https://unknown-blog.example/post").tier == 3
