# Cursor workflow

1. Open this repo in Cursor.
2. Read `AGENTS.md` and `.cursor/rules/` — they are the rules for
   the Cursor agent. Do not delete or weaken them.
3. Work one prompt at a time, in order, from `docs/prompts/`:
   - `01-collector.md` — RSS + search collection, dedupe, 24h window
   - `02-summarizer.md` — briefing with one citation per claim
   - `03-evaluator.md` — full RAGAS run wired into `evaluate`
   - `04-market-state.md` — weekly market-state email
   - `05-email.md` — SMTP sending, quiet-day email
4. After each step: `python -m pytest -q` and
   `python -m personal_research_agent evaluate`.
5. Commit in small steps, one prompt per commit, with a message
   that says what changed and what was tested.
