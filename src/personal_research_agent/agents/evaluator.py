"""Evaluator agent: RAGAS faithfulness + context precision/recall.

The offline check below runs without an API key: a briefing passes
only if every claim cites a source that was actually collected.
The full RAGAS run (ragas package, LLM judge) is the metric of record
— see docs/ARCHITECTURE.md. Offline scores are labelled as such and
are never presented as RAGAS metrics.
"""

from __future__ import annotations

import asyncio
import html
import math
import os
import re
from collections.abc import Callable
from typing import Any

from ..models import Briefing, Item

DEFAULT_MODEL = "claude-sonnet-5-6"
RagasRunner = Callable[[dict[str, Any]], dict[str, Any]]

_SCRIPT_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_BLOCK_RE = re.compile(
    r"</?(p|div|br|li|h[1-6]|tr|section|article|header|footer)\b[^>]*>",
    re.IGNORECASE,
)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_STANDARD_JUDGMENT_RE = re.compile(
    r"de[- ]facto standard|closest thing to a (?:de[- ]facto )?standard|"
    r"industry standard|production standard",
    re.IGNORECASE,
)
_ABSENCE_NOTE_RE = re.compile(
    r"no (?:fetched )?source calls .+\ba de[- ]facto standard\b",
    re.IGNORECASE,
)


def llm_model() -> str:
    """Judge model comes from LLM_MODEL so it is not hard-coded in several places."""
    return os.environ.get("LLM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def _asserts_standard_judgment(text: str) -> bool:
    if _ABSENCE_NOTE_RE.search(text or ""):
        return False
    return bool(_STANDARD_JUDGMENT_RE.search(text or ""))


def _source_supports_standard_judgment(item: Item | None) -> bool:
    if item is None:
        return False
    return bool(_STANDARD_JUDGMENT_RE.search(item_source_text(item)))


def claim_is_grounded(claim_text: str, citation_url: str, briefing: Briefing) -> bool:
    """Citation must be collected. Market-state standard judgments need source support."""
    by_url = {item.url: item for item in briefing.items}
    item = by_url.get(citation_url)
    if item is None:
        return False
    if briefing.kind == "market-state" and _asserts_standard_judgment(claim_text):
        return _source_supports_standard_judgment(item)
    return True


def groundedness(briefing: Briefing) -> float:
    """Fraction of claims whose citation is one of the collected items."""
    if not briefing.claims:
        return 1.0 if briefing.kind == "no-news" else 0.0
    ok = sum(
        1
        for claim in briefing.claims
        if claim_is_grounded(claim.text, claim.citation_url, briefing)
    )
    return ok / len(briefing.claims)


def plain_text(raw: str) -> str:
    """Turn a fetched HTML or text body into the source text the judge reads."""
    text = raw or ""
    if "<" in text and ">" in text:
        text = _SCRIPT_RE.sub(" ", text)
        text = _BLOCK_RE.sub("\n", text)
        text = _TAG_RE.sub(" ", text)
        text = html.unescape(text)
    return _WS_RE.sub(" ", text).strip()


def item_source_text(item: Item) -> str:
    """Full fetched article text when present; otherwise the collected summary."""
    fetched = plain_text(item.body)
    if fetched:
        return fetched
    return plain_text(item.summary)


def ragas_sample(briefing: Briefing, *, reference: str | None = None) -> dict[str, Any]:
    """Map a briefing onto the RAGAS single-turn fields."""
    contexts = [_item_context(item) for item in briefing.items]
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
    return evaluate_with_report(
        briefing,
        reference=reference,
        dry_run=dry_run,
        run_ragas=run_ragas,
    )["scores"]


def evaluate_with_report(
    briefing: Briefing,
    *,
    reference: str | None = None,
    dry_run: bool = False,
    run_ragas: RagasRunner | None = None,
) -> dict[str, Any]:
    """Return scores plus a per-statement report. Offline checks stay labelled."""
    scores: dict[str, float] = {"faithfulness_offline": groundedness(briefing)}
    statements = offline_statements(briefing)
    if dry_run or not _can_run_ragas(run_ragas):
        return {"scores": scores, "statements": statements}
    if not _ragas_ready(briefing):
        return {"scores": scores, "statements": statements}
    sample = ragas_sample(briefing, reference=reference)
    raw = (run_ragas or run_ragas_metrics)(sample)
    scores.update(_standard_ragas_scores(raw))
    ragas_statements = raw.get("statements")
    if isinstance(ragas_statements, list) and ragas_statements:
        statements = [_normalise_statement(row, sample) for row in ragas_statements]
    return {"scores": scores, "statements": statements}


def offline_statements(briefing: Briefing) -> list[dict[str, Any]]:
    """Citation check used when RAGAS is not running. Not a RAGAS metric."""
    by_url = {item.url: item for item in briefing.items}
    rows: list[dict[str, Any]] = []
    for claim in briefing.claims:
        item = by_url.get(claim.citation_url)
        cited = item is not None
        supported = cited and claim_is_grounded(claim.text, claim.citation_url, briefing)
        if not cited:
            reason = "The claim is uncited or cites a source that was not collected."
        elif not supported:
            reason = (
                "The claim calls a tool a de-facto standard, but the cited "
                "source does not say so."
            )
        else:
            reason = "The claim cites a collected source."
        rows.append(
            {
                "statement": claim.text,
                "supported": supported,
                "reason": reason,
                "source_text": item_source_text(item) if item is not None else "",
            }
        )
    return rows


def run_ragas_metrics(sample: dict[str, Any]) -> dict[str, Any]:
    """Run RAGAS faithfulness, context precision, and context recall."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is required for the full RAGAS run")
    return asyncio.run(_score_with_ragas(sample, api_key=api_key))


def _item_context(item: Item) -> str:
    source = item_source_text(item)
    return "\n".join(part for part in (item.title, source, item.url) if part)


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


def _standard_ragas_scores(raw: dict[str, Any]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for name in ("faithfulness", "context_precision", "context_recall"):
        if name not in raw:
            raise RuntimeError(f"RAGAS run did not return {name}")
        value = float(raw[name])
        if math.isnan(value):
            raise RuntimeError(f"RAGAS {name} returned NaN")
        scores[name] = value
    return scores


def _joined_context(sample: dict[str, Any]) -> str:
    contexts = sample.get("retrieved_contexts") or []
    return "\n".join(str(item) for item in contexts)


def _normalise_statement(row: Any, sample: dict[str, Any]) -> dict[str, Any]:
    data = row if isinstance(row, dict) else {}
    source_text = str(data.get("source_text") or "") or _joined_context(sample)
    return {
        "statement": str(data.get("statement") or ""),
        "supported": bool(data.get("supported")),
        "reason": str(data.get("reason") or ""),
        "source_text": source_text,
    }


async def _score_with_ragas(sample: dict[str, Any], *, api_key: str) -> dict[str, Any]:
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
    context_str = "\n".join(contexts)

    faithfulness_metric = Faithfulness(llm=llm)
    generated = await faithfulness_metric._create_statements(user_input, response)
    statement_rows: list[dict[str, Any]] = []
    if not generated:
        faithfulness_value = float("nan")
    else:
        verdicts = await faithfulness_metric._create_verdicts(generated, context_str)
        faithfulness_value = float(faithfulness_metric._compute_score(verdicts))
        statement_rows = [
            {
                "statement": row.statement,
                "supported": bool(row.verdict),
                "reason": row.reason,
                "source_text": context_str,
            }
            for row in verdicts.statements
        ]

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
        "faithfulness": faithfulness_value,
        "context_precision": float(precision.value),
        "context_recall": float(recall.value),
        "statements": statement_rows,
    }
