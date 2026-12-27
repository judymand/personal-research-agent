# personal-research-agent

A personal research agent that follows one topic, brings only what is new
and worth reading, and summarises it with sources.

**MVP topic:** LLM agents in production
**MVP decisions (locked 2026-12-24):**
- Daily check. A news briefing is sent only when there are relevant items.
  On a quiet day, send only a short "no news found" email.
- A separate "market state" email once a week, on **Sunday morning**,
  regardless of news. It answers: what is most used today, what is the
  de-facto standard, when it does *not* fit, and who is challenging it.
- Every claim in a briefing must be grounded in a cited source.
- Evaluation uses an existing metric: RAGAS
  `faithfulness` and `context precision / recall`.

## How it works

```
Topic (config/topics.yaml)
  -> SourceChecker   checks which sources are trustworthy for this topic
  -> Collector       fetches items from the last 24h (daily) / last 7 days (weekly)
  -> Summarizer      keeps only the essentials, with a citation per claim
  -> Evaluator       scores faithfulness + context precision/recall (RAGAS)
  -> Briefing        daily briefing, "no news", or Sunday market-state email
```

## Quickstart

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e ".[llm,eval]"   # editable install; llm + RAGAS extras
cp .env.example .env   # set ANTHROPIC_API_KEY, LLM_MODEL, and email settings
python -m personal_research_agent daily
python -m personal_research_agent daily --dry-run
python -m personal_research_agent market-state
python -m personal_research_agent market-state --dry-run
python -m personal_research_agent evaluate
python -m personal_research_agent evaluate --dry-run   # offline groundedness only
python -m personal_research_agent evaluate --report out/eval-report.json
```

Create the virtualenv as `venv`. This checkout sits on an iCloud-synced
Desktop, where macOS sets the hidden flag on dotted folders such as
`.venv`. Python 3.12 skips hidden `.pth` files, and the editable
install uses that `.pth` file to put `src` on `sys.path`.

No API key? The pipeline still runs in `--dry-run` mode with the
sample items in `eval/golden_examples.json`, so the briefing logic,
deduplication and the offline groundedness check can be reviewed
without cost. `--dry-run` prints the email and does not send it, and
needs neither an API key nor SMTP credentials. The full RAGAS run
needs the `eval` extras and `ANTHROPIC_API_KEY`. Live sending uses
the SMTP settings in `.env`.

## Project layout

- `src/personal_research_agent/agents/` — the four agents
- `config/topics.yaml` — the MVP topic and its keywords
- `config/sources.yaml` — trusted sources, by tier
- `eval/` — golden examples and the evaluation harness
- `docs/ARCHITECTURE.md` — design decisions
- `docs/prompts/` — prompts for the Cursor agent to build each next step
- `.cursor/rules/` — rules the Cursor agent must follow when building

## Building with Cursor

Open this repo in Cursor. The rules in `.cursor/rules/` and `AGENTS.md`
tell the Cursor agent the architecture, the locked decisions, and what
it must not change without asking. Start with
`docs/prompts/01-collector.md`.
