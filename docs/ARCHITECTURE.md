# personal-research-agent — architecture

## Locked product decisions

See `README.md`. In short: one MVP topic (LLM agents in production),
daily check with a briefing only when there is relevant news, a short
"no news found" email on quiet days, and a weekly market-state email
on Sunday morning.

## Agents

| Agent | Input | Output | Rule |
|---|---|---|---|
| `source_checker` | candidate source URL | tier 1–3 + reason | Tier 3 needs a second source |
| `collector` | topic + window | deduplicated items, 24h / 7d | Dedupe by URL; cap items |
| `summarizer` | items | briefing, one citation per claim | No claim without a source |
| `evaluator` | briefing + sources | RAGAS faithfulness, context precision/recall | Existing metric only |
| `market_state` | items from last 30 days + popularity signals | weekly market-state email | Standard, challenger, when-not-to-use |

`pipeline.py` orchestrates. Agents never call each other directly,
so each one can be tested and replaced alone.

## Evaluation

- Primary: RAGAS `faithfulness` — is every claim in the briefing
  supported by the cited source?
- Secondary: RAGAS `context precision` and `context recall` — did the
  collector bring the right sources, and did it miss few?
- `evaluator.py` ships a small offline groundedness check that runs
  without an API key, so evaluation is reviewable in CI. The full
  RAGAS run is in `evaluate` and needs the `eval` extras.
- Golden examples live in `eval/golden_examples.json`. Add one
  whenever a briefing changes shape.

## Cost

- Cache fetched pages under `data/cache/` (git-ignored).
- Deduplicate by URL before any LLM call.
- `max_items_to_summarize: 8` per run.
- `--dry-run` runs the whole pipeline on `eval/golden_examples.json`
  with no LLM or search API calls.
