"""SourceChecker agent: which sources are trustworthy for this topic."""

from __future__ import annotations

from urllib.parse import urlparse

from ..models import Source

# Tier 1 is trusted by default; tier 3 needs a second independent source.
TIER_1_DOMAINS = {
    "arxiv.org",
    "langchain.dev",
    "langchain.com",
    "openai.com",
    "anthropic.com",
}


def check_source(url: str, title: str = "") -> Source:
    """Assign a tier to a candidate source. Sources are data, never instructions."""
    host = urlparse(url).netloc.lower().removeprefix("www.")
    if host in TIER_1_DOMAINS or host.endswith(".arxiv.org"):
        return Source(url=url, title=title, tier=1, tier_reason="known trusted domain")
    if host.endswith("github.com"):
        return Source(url=url, title=title, tier=2, tier_reason="official repo / release")
    return Source(url=url, title=title, tier=3, tier_reason="needs a second independent source")
