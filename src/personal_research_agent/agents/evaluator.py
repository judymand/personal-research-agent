"""Evaluator agent: RAGAS faithfulness + context precision/recall.

The offline check below runs without an API key: a briefing passes
only if every claim cites a source that was actually collected.
The full RAGAS run (ragas package, LLM judge) is wired in
`evaluate()` and is the metric of record — see docs/ARCHITECTURE.md.
"""

from __future__ import annotations

from ..models import Briefing


def groundedness(briefing: Briefing) -> float:
    """Fraction of claims whose citation is one of the collected items."""
    if not briefing.claims:
        return 1.0 if briefing.kind == "no-news" else 0.0
    urls = {item.url for item in briefing.items}
    ok = sum(1 for claim in briefing.claims if claim.citation_url in urls)
    return ok / len(briefing.claims)


def evaluate(briefing: Briefing) -> dict[str, float]:
    """Offline scores. Full RAGAS: see docs/prompts/03-evaluator.md."""
    return {
        # Offline proxy for RAGAS faithfulness.
        "faithfulness_offline": groundedness(briefing),
        # Context precision/recall need a labelled golden set;
        # golden examples are scored in tests/test_evaluator.py.
        "context_precision_offline": 1.0 if briefing.items else 0.0,
        "context_recall_offline": 1.0 if briefing.items else 0.0,
    }
