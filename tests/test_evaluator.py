import json
from pathlib import Path

from personal_research_agent.agents.collector import cache_file_for
from personal_research_agent.agents.evaluator import (
    evaluate,
    evaluate_with_report,
    groundedness,
    ragas_sample,
)
from personal_research_agent.models import Briefing, Claim
from personal_research_agent.pipeline import (
    daily_briefing,
    load_golden_reference,
    load_sample_items,
    run_evaluation,
)

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "eval" / "golden_examples.json"


def _golden_briefing() -> Briefing:
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    items = load_sample_items()
    claims = [
        Claim(text=row["text"], citation_url=row["citation_url"])
        for row in data["briefing"]["claims"]
    ]
    return Briefing(
        topic=data["topic"],
        kind="daily",
        items=items,
        claims=claims,
        body="\n".join(f"- {claim.text} [{claim.citation_url}]" for claim in claims),
    )


def test_evaluate_golden_examples():
    briefing = daily_briefing(load_sample_items(), dry_run=True)
    scores = evaluate(briefing, dry_run=True)
    assert scores["faithfulness_offline"] == 1.0
    assert "faithfulness" not in scores
    assert "context_precision" not in scores
    assert "context_recall" not in scores


def test_golden_briefing_is_fully_cited():
    briefing = _golden_briefing()
    assert groundedness(briefing) == 1.0
    urls = {item.url for item in briefing.items}
    assert all(claim.citation_url in urls for claim in briefing.claims)


def test_uncited_claim_fails_offline_groundedness():
    briefing = _golden_briefing()
    briefing.claims.append(Claim(text="invented", citation_url="https://example.com/999"))
    scores = evaluate(briefing, dry_run=True)
    assert scores["faithfulness_offline"] < 1.0


def test_invented_claim_fails_and_report_lists_it_unsupported():
    briefing = _golden_briefing()
    invented = "A secret lab released AGI yesterday."
    briefing.claims.append(Claim(text=invented, citation_url="https://example.com/invented"))
    briefing.body = "\n".join(
        f"- {claim.text} [{claim.citation_url}]" for claim in briefing.claims
    )
    result = evaluate_with_report(briefing, dry_run=True)
    assert result["scores"]["faithfulness_offline"] < 1.0
    assert "faithfulness" not in result["scores"]
    match = [row for row in result["statements"] if row["statement"] == invented]
    assert match
    assert match[0]["supported"] is False
    assert match[0]["reason"]
    assert "source_text" in match[0]


def test_ragas_sample_uses_golden_reference_and_collected_sources():
    briefing = _golden_briefing()
    sample = ragas_sample(briefing, reference=load_golden_reference())
    assert sample["user_input"] == "LLM agents in production"
    assert sample["reference"] == load_golden_reference()
    assert sample["retrieved_contexts"]
    for item in briefing.items:
        matching = [context for context in sample["retrieved_contexts"] if item.url in context]
        assert matching
        assert item.body
        assert item.body in matching[0]
        assert matching[0] != item.title
    for claim in briefing.claims:
        assert claim.text in sample["response"]


def test_full_ragas_run_uses_standard_metric_names():
    briefing = _golden_briefing()
    seen: dict[str, object] = {}

    def fake_ragas(sample: dict) -> dict[str, float]:
        seen["sample"] = sample
        return {
            "faithfulness": 1.0,
            "context_precision": 0.8,
            "context_recall": 0.9,
        }

    scores = evaluate(
        briefing,
        reference=load_golden_reference(),
        run_ragas=fake_ragas,
    )
    assert scores["faithfulness_offline"] == 1.0
    assert scores["faithfulness"] == 1.0
    assert scores["context_precision"] == 0.8
    assert scores["context_recall"] == 0.9
    assert seen["sample"]["reference"] == load_golden_reference()


def test_dry_run_evaluation_does_not_call_ragas():
    briefing = daily_briefing(load_sample_items(), dry_run=True)

    def boom(_sample: dict) -> dict[str, float]:
        raise AssertionError("dry-run must not call RAGAS")

    scores = run_evaluation(briefing, dry_run=True)
    assert scores["faithfulness_offline"] == 1.0
    scores = evaluate(briefing, dry_run=True, run_ragas=boom)
    assert "faithfulness" not in scores


def test_evaluate_without_api_key_stays_offline(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    briefing = _golden_briefing()
    scores = evaluate(briefing, reference=load_golden_reference())
    assert scores == {"faithfulness_offline": 1.0}


def test_ragas_report_lists_unsupported_invented_statement():
    briefing = _golden_briefing()
    invented = "A secret lab released AGI yesterday."
    briefing.claims.append(Claim(text=invented, citation_url=briefing.items[0].url))
    briefing.body = "\n".join(
        f"- {claim.text} [{claim.citation_url}]" for claim in briefing.claims
    )

    def fake_ragas(sample: dict) -> dict:
        pairs = zip(briefing.items, sample["retrieved_contexts"], strict=True)
        assert all(item.body in context for item, context in pairs)
        return {
            "faithfulness": 0.75,
            "context_precision": 1.0,
            "context_recall": 1.0,
            "statements": [
                {
                    "statement": invented,
                    "supported": False,
                    "reason": "The retrieved sources do not mention a secret lab or AGI.",
                    "source_text": sample["retrieved_contexts"][0],
                }
            ],
        }

    result = evaluate_with_report(
        briefing,
        reference=load_golden_reference(),
        run_ragas=fake_ragas,
    )
    assert result["scores"]["faithfulness_offline"] == 1.0
    assert result["scores"]["faithfulness"] == 0.75
    match = [row for row in result["statements"] if row["statement"] == invented]
    assert match
    assert match[0]["supported"] is False
    assert "secret lab" in match[0]["reason"]
    assert briefing.items[0].body in match[0]["source_text"]


def test_ragas_sample_prefers_cached_article_text(tmp_path: Path):
    briefing = _golden_briefing()
    item = briefing.items[0]
    cached = "Full cached article: LangGraph builds stateful multi-agent applications in production."
    cache_file_for(item.url, tmp_path).write_text(
        json.dumps({"url": item.url, "fetched_at": "2026-12-24T12:00:00+00:00", "body": cached}),
        encoding="utf-8",
    )
    item.body = item.title
    run_evaluation(briefing, dry_run=True, cache_dir=tmp_path)
    sample = ragas_sample(briefing)
    matching = [context for context in sample["retrieved_contexts"] if item.url in context]
    assert matching
    assert cached in matching[0]
    assert matching[0] != item.title


def test_evaluate_report_writes_statement_details(tmp_path: Path):
    briefing = daily_briefing(load_sample_items(), dry_run=True)
    report_path = tmp_path / "eval-report.json"
    scores = run_evaluation(briefing, dry_run=True, report_path=report_path)
    assert scores["faithfulness_offline"] == 1.0
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["faithfulness_offline"] == 1.0
    assert "faithfulness" not in payload
    assert payload["statements"]
    for row in payload["statements"]:
        assert set(row) >= {"statement", "supported", "reason", "source_text"}
        assert row["supported"] is True
        assert row["source_text"]
