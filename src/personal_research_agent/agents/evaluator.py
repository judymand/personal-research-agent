"""Evaluator agent: RAGAS faithfulness + context precision/recall.

The offline check below runs without an API key: a briefing passes
only if every claim cites a source that was actually collected.
The full RAGAS run (ragas package, LLM judge) is the metric of record
— see docs/ARCHITECTURE.md. Offline scores are labelled as such and
are never presented as RAGAS metrics.
"""

from __future__ import annotations

import asyncio
import math
import os
from collections.abc import Callable
from typing import Any

from ..models import Briefing

DEFAULT_MODEL = "claude-sonnet-5-6"
RagasRunner = Callable[[dict[str, Any]], dict[str, float]]


def llm_model() -> str:
    """Judge model comes from LLM_MODEL so it is not hard-coded in several places."""
    return os.environ.get("LLM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def groundedness(briefing: Briefing) -> float:
    """Fraction of claims whose citation is one of the collected items."""
    if not briefing.claims:
        return 1.0 if briefing.kind == "no-news" else 0.0
    urls = {item.url for item in briefing.items}
    ok = sum(1 for claim in briefing.claims if claim.citation_url in urls)
    return ok / len(briefing.claims)


def ragas_sample(briefing: Briefing, *, reference: str | None = None) -> dict[str, Any]:
    """Map a briefing onto the RAGAS single-turn fields."""
    contexts = [_item_context(item.title, item.summary, item.url) for item in briefing.items]
    response = briefing.body.strip() or "\n".join(claim.text for claim in briefing.claims)
    ref = (reference or "").strip() or "\n".join(claim.text for claim in briefing.claims)
    return {
        "user_input": briefing.topic,
        "retrieved_contexts": contexts,
        "response": response,
        "reference": ref,
    }


def evaluate(
    briefing: Briefing,
    *,
    reference: str | None = None,
    dry_run: bool = False,
    run_ragas: RagasRunner | None = None,
) -> dict[str, float]:
    """Score a briefing. Offline groundedness always runs; RAGAS needs a key."""
    scores = {"faithfulness_offline": groundedness(briefing)}
    if dry_run or not _can_run_ragas(run_ragas):
        return scores
    if not _ragas_ready(briefing):
        return scores
    sample = ragas_sample(briefing, reference=reference)
    ragas_scores = (run_ragas or run_ragas_metrics)(sample)
    scores.update(_standard_ragas_scores(ragas_scores))
    return scores


def run_ragas_metrics(sample: dict[str, Any]) -> dict[str, float]:
    """Run RAGAS faithfulness, context precision, and context recall."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is required for the full RAGAS run")
    return asyncio.run(_score_with_ragas(sample, api_key=api_key))


def _item_context(title: str, summary: str, url: str) -> str:
    return "\n".join(part for part in (title, summary, url) if part)


def _can_run_ragas(run_ragas: RagasRunner | None) -> bool:
    if run_ragas is not None:
        return True
    if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        return False
    try:
        import ragas  # noqa: F401
    except ImportError:
        return False
    return True


def _ragas_ready(briefing: Briefing) -> bool:
    return bool(briefing.items and briefing.claims and briefing.topic)


def _standard_ragas_scores(raw: dict[str, float]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for name in ("faithfulness", "context_precision", "context_recall"):
        if name not in raw:
            raise RuntimeError(f"RAGAS run did not return {name}")
        value = float(raw[name])
        if math.isnan(value):
            raise RuntimeError(f"RAGAS {name} returned NaN")
        scores[name] = value
    return scores


async def _score_with_ragas(sample: dict[str, Any], *, api_key: str) -> dict[str, float]:
    from anthropic import AsyncAnthropic
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness

    client = AsyncAnthropic(api_key=api_key)
    llm = llm_factory(
        llm_model(),
        provider="anthropic",
        client=client,
        max_tokens=2048,
    )
    user_input = str(sample["user_input"])
    response = str(sample["response"])
    reference = str(sample["reference"])
    contexts = [str(item) for item in sample["retrieved_contexts"]]
    faithfulness = await Faithfulness(llm=llm).ascore(
        user_input=user_input,
        response=response,
        retrieved_contexts=contexts,
    )
    precision = await ContextPrecision(llm=llm).ascore(
        user_input=user_input,
        reference=reference,
        retrieved_contexts=contexts,
    )
    recall = await ContextRecall(llm=llm).ascore(
        user_input=user_input,
        retrieved_contexts=contexts,
        reference=reference,
    )
    return {
        "faithfulness": float(faithfulness.value),
        "context_precision": float(precision.value),
        "context_recall": float(recall.value),
    }
