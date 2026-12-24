from personal_research_agent.agents.evaluator import evaluate
from personal_research_agent.pipeline import daily_briefing, load_sample_items


def test_evaluate_golden_examples():
    briefing = daily_briefing(load_sample_items(), dry_run=True)
    scores = evaluate(briefing)
    assert scores["faithfulness_offline"] == 1.0
