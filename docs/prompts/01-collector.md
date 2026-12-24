# Prompt 01 — Collector

Build the real collector in `src/personal_research_agent/agents/collector.py`.

- Fetch the feeds in `config/sources.yaml` (RSS via feedparser).
- Keep only items published inside the configured window
  (24h for daily, 7d for weekly).
- Deduplicate by URL, keep the newest.
- Apply `source_checker.check_source` to every item; drop tier-3
  items unless a second independent source confirms them.
- Cache fetched pages under `data/cache/` (git-ignored).
- Do not change the locked decisions in `AGENTS.md`.
- Add tests in `tests/test_pipeline.py`. Run `python -m pytest -q`.
