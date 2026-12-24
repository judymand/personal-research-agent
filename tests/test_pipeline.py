from personal_research_agent.agents.collector import deduplicate
from personal_research_agent.agents.evaluator import groundedness
from personal_research_agent.agents.source_checker import check_source
from personal_research_agent.agents.summarizer import no_news_briefing, summarize
from personal_research_agent.models import Claim, Item
from personal_research_agent.pipeline import daily_briefing


def _item(i: int) -> Item:
    return Item(id=str(i), title=f"Item {i}", url=f"https://example.com/{i}")


def test_deduplicate_by_url():
    items = [_item(1), _item(1), _item(2)]
    assert len(deduplicate(items)) == 2


def test_quiet_day_is_no_news_not_invented():
    briefing = daily_briefing([_item(1)])
    assert briefing.kind == "no-news"
    assert "No relevant news" in briefing.body


def test_summarize_cites_every_claim():
    briefing = summarize("LLM agents in production", [_item(1), _item(2)])
    assert briefing.claims
    assert groundedness(briefing) == 1.0


def test_uncited_claim_fails_groundedness():
    briefing = summarize("LLM agents in production", [_item(1)])
    briefing.claims.append(Claim(text="invented", citation_url="https://example.com/999"))
    assert groundedness(briefing) < 1.0


def test_no_news_briefing_passes():
    assert groundedness(no_news_briefing("LLM agents in production")) == 1.0


def test_source_checker_tiers():
    assert check_source("https://arxiv.org/abs/1234").tier == 1
    assert check_source("https://unknown-blog.example/post").tier == 3
