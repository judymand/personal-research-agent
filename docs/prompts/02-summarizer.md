# Prompt 02 — Summarizer (Claude)

Wire the real LLM summarizer in `src/personal_research_agent/agents/summarizer.py`.

Use **Claude** as the LLM for this project.

- API key: `ANTHROPIC_API_KEY` from `.env` — never hard-code it,
  never commit `.env`, never put the key in chat or in git.
  Add `ANTHROPIC_API_KEY=` to `.env.example` if it is not there yet.
- Library: `langchain-anthropic` (`ChatAnthropic`), or the
  `anthropic` SDK directly. Add it to the dependencies.
- Model: Claude Sonnet for the summarizer. Keep the model name in
  an env var (`LLM_MODEL`, e.g. a current `claude-sonnet-*` model),
  not hard-coded in several places.
- Input: deduplicated items (max `max_items_to_summarize`).
- Output: a briefing with one citation per claim. No claim without
  a source — drop the claim instead of inventing a citation.
- Keep only the essentials: what changed, why it matters, link.
- Keep the `--dry-run` path working without an API key.
- Add a golden example in `eval/golden_examples.json` for the new
  briefing shape. Run `python -m pytest -q`.
