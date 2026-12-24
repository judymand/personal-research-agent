# Prompt 03 — Evaluator (full RAGAS)

Wire the full RAGAS run in `src/personal_research_agent/agents/evaluator.py`.

- Metrics: `faithfulness`, `context precision`, `context recall`.
- Use the `ragas` package (see `pyproject.toml` `[project.optional-dependencies] eval`).
- Keep the offline groundedness check: it must run without an API key.
- Do not invent a custom score and present it as a standard metric.
- Add a test in `tests/test_evaluator.py` with the golden examples.
  Run `python -m pytest -q` and `python -m personal_research_agent evaluate`.
