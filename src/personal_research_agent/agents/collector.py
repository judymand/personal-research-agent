"""Collector agent: fetch items in the window, deduplicate by URL."""

from __future__ import annotations

from ..models import Item


def deduplicate(items: list[Item]) -> list[Item]:
    """Keep the first item per URL; later duplicates are dropped."""
    seen: set[str] = set()
    out: list[Item] = []
    for item in items:
        if item.url in seen:
            continue
        seen.add(item.url)
        out.append(item)
    return out


def filter_by_window(items: list[Item], *, min_items: int = 0) -> list[Item]:
    """MVP helper: the caller already filtered by published date.

    Kept as a separate step so the window rule is testable on its own.
    """
    return deduplicate(items)
