# Prompt 05 — Email

Wire SMTP sending for briefings.

- Daily briefing, quiet-day "no news found" email, and Sunday
  market-state email — all via the settings in `.env.example`.
- Never send a briefing that failed evaluation.
- Log what was sent (kind, date, item count) — no email content
  with secrets in logs.
- Add a `--dry-run` mode that prints the email instead of sending it.
