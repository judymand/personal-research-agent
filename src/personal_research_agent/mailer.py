"""SMTP delivery for daily, quiet-day, and Sunday market-state emails.

Settings come only from the environment (.env). Passwords are never
logged, printed, or written into source.
"""

from __future__ import annotations

import logging
import os
import smtplib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from email.message import EmailMessage

from .briefing import render
from .models import Briefing

logger = logging.getLogger(__name__)

SendFn = Callable[[EmailMessage], None]

SUBJECTS = {
    "daily": "Daily briefing — {topic}",
    "no-news": "No news found — {topic}",
    "market-state": "Market state — {topic}",
}


@dataclass(frozen=True)
class SmtpSettings:
    host: str
    port: int
    user: str
    password: str
    to_addr: str
    from_addr: str


def load_smtp_settings() -> SmtpSettings:
    """Read SMTP settings from the environment. Never from source."""
    port_raw = os.environ.get("SMTP_PORT", "587").strip() or "587"
    from_addr = os.environ.get("BRIEFING_FROM", "").strip()
    return SmtpSettings(
        host=os.environ.get("SMTP_HOST", "").strip(),
        port=int(port_raw),
        user=os.environ.get("SMTP_USER", "").strip(),
        password=os.environ.get("SMTP_PASSWORD", ""),
        to_addr=os.environ.get("BRIEFING_TO", "").strip(),
        from_addr=from_addr or "personal-research-agent@localhost",
    )


def smtp_ready(settings: SmtpSettings | None = None) -> bool:
    """True when host and recipient are set. Dry-run does not need this."""
    cfg = settings or load_smtp_settings()
    return bool(cfg.host and cfg.to_addr)


def email_subject(briefing: Briefing) -> str:
    template = SUBJECTS.get(briefing.kind, "{topic}")
    return template.format(topic=briefing.topic)


def build_message(briefing: Briefing, settings: SmtpSettings | None = None) -> EmailMessage:
    """Build a plain-text email. The body is the rendered briefing."""
    cfg = settings or load_smtp_settings()
    message = EmailMessage()
    message["Subject"] = email_subject(briefing)
    message["From"] = cfg.from_addr
    message["To"] = cfg.to_addr
    message.set_content(render(briefing))
    return message


def format_dry_run_email(briefing: Briefing, settings: SmtpSettings | None = None) -> str:
    """Printable email for --dry-run. Works without SMTP credentials."""
    cfg = settings or load_smtp_settings()
    to_addr = cfg.to_addr or "(BRIEFING_TO unset)"
    return (
        f"To: {to_addr}\n"
        f"From: {cfg.from_addr}\n"
        f"Subject: {email_subject(briefing)}\n"
        f"\n"
        f"{render(briefing)}"
    )


def send_smtp(message: EmailMessage, settings: SmtpSettings | None = None) -> None:
    """Send via SMTP using environment settings. Never logs the password."""
    cfg = settings or load_smtp_settings()
    if not smtp_ready(cfg):
        raise RuntimeError("SMTP_HOST and BRIEFING_TO must be set to send email")
    if cfg.port == 465:
        client: smtplib.SMTP = smtplib.SMTP_SSL(cfg.host, cfg.port, timeout=30)
    else:
        client = smtplib.SMTP(cfg.host, cfg.port, timeout=30)
    try:
        client.ehlo()
        if cfg.port != 465:
            client.starttls()
            client.ehlo()
        if cfg.user:
            client.login(cfg.user, cfg.password)
        client.send_message(message)
    finally:
        try:
            client.quit()
        except smtplib.SMTPException:
            client.close()


def log_sent(*, kind: str, date: str, item_count: int) -> None:
    """Log what was sent. Kind, date, and item count only — no email body."""
    logger.info("sent kind=%s date=%s item_count=%s", kind, date, item_count)


def log_dry_run(*, kind: str, date: str, item_count: int) -> None:
    """Log a dry-run print. Nothing was sent."""
    logger.info("dry-run kind=%s date=%s item_count=%s sent=false", kind, date, item_count)


_SCORE_LOG_ORDER = (
    "faithfulness",
    "faithfulness_offline",
    "context_precision",
    "context_recall",
)


def log_blocked(
    *,
    kind: str,
    date: str,
    item_count: int,
    reason: str,
    scores: Mapping[str, float] | None = None,
    report: str | None = None,
) -> None:
    """Log that sending was blocked. No email body, no secrets."""
    parts = [
        f"blocked kind={kind}",
        f"date={date}",
        f"item_count={item_count}",
        f"reason={reason}",
    ]
    if scores:
        for name in _SCORE_LOG_ORDER:
            if name in scores:
                parts.append(f"{name}={scores[name]}")
    if report:
        parts.append(f"report={report}")
    logger.info(" ".join(parts))
