import json
from pathlib import Path

from personal_research_agent.agents.evaluator import evaluate, groundedness, ragas_sample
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


def test_ragas_sample_uses_golden_reference_and_collected_sources():
    briefing = _golden_briefing()
    sample = ragas_sample(briefing, reference=load_golden_reference())
    assert sample["user_input"] == "LLM agents in production"
    assert sample["reference"] == load_golden_reference()
    assert sample["retrieved_contexts"]
    for item in briefing.items:
        assert any(item.url in context for context in sample["retrieved_contexts"])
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
