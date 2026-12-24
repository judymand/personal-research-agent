# Prompt 02 — Summarizer

Wire the real LLM summarizer in `src/personal_research_agent/agents/summarizer.py`.

- Input: deduplicated items (max `max_items_to_summarize`).
- Output: a briefing with one citation per claim. No claim without
  a source — drop the claim instead of inventing a citation.
- Keep only the essentials: what changed, why it matters, link.
- Keep the `--dry-run` path working without an API key.
- Add a golden example in `eval/golden_examples.json` for the new
  briefing shape. Run `python -m pytest -q`.
