import json
from datetime import UTC, datetime
from email.message import EmailMessage
from pathlib import Path

from personal_research_agent.cli import main
from personal_research_agent.mailer import send_smtp
from personal_research_agent.models import Briefing, Claim, Item
from personal_research_agent.pipeline import (
    MARKET_STATE_EVAL_REPORT,
    daily_briefing,
    deliver_briefing,
    load_sample_items,
    market_state_email_for_sunday,
    run_daily,
    run_market_state,
)

THURSDAY = datetime(2026, 12, 24, 8, 0, tzinfo=UTC)
SUNDAY = datetime(2026, 12, 27, 8, 0, tzinfo=UTC)
TOPIC = "LLM agents in production"


def _item(i: int) -> Item:
    return Item(
        id=str(i),
        title=f"Item {i} on LLM agents in production",
        url=f"https://example.com/{i}",
        summary=f"Item {i} describes a production agent runtime.",
        body=f"Item {i} describes a production agent runtime.",
    )


def _record_sends() -> tuple[list[EmailMessage], object]:
    sent: list[EmailMessage] = []

    def fake_send(message: EmailMessage) -> None:
        sent.append(message)

    return sent, fake_send


def test_dry_run_sends_nothing(capsys, monkeypatch, caplog):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("SMTP_HOST", raising=False)
    monkeypatch.delenv("SMTP_PASSWORD", raising=False)
    monkeypatch.delenv("BRIEFING_TO", raising=False)

    def boom(*_args, **_kwargs):
        raise AssertionError("dry-run must not send email")

    monkeypatch.setattr("personal_research_agent.pipeline.send_smtp", boom)
    monkeypatch.setattr("personal_research_agent.mailer.send_smtp", boom)

    with caplog.at_level("INFO"):
        assert main(["daily", "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "Subject:" in printed
    assert "Daily briefing" in printed
    assert "sent=false" in caplog.text
    assert "SMTP_PASSWORD" not in caplog.text
    assert "SMTP_PASSWORD" not in printed


def test_failed_evaluation_blocks_sending(caplog, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    sent, fake_send = _record_sends()
    briefing = daily_briefing(load_sample_items(), dry_run=True)
    briefing.claims.append(
        Claim(text="Invented claim with no source.", citation_url="https://example.com/invented")
    )
    briefing.body = "\n".join(
        f"- {claim.text} [{claim.citation_url}]" for claim in briefing.claims
    )

    with caplog.at_level("INFO"):
        result = deliver_briefing(
            briefing,
            dry_run=False,
            now=THURSDAY,
            send=fake_send,
            fetch_missing=False,
        )

    assert result["blocked"] is True
    assert result["sent"] is False
    assert sent == []
    assert "blocked" in caplog.text
    assert "evaluation_failed" in caplog.text
    assert "Invented claim" not in caplog.text


def test_quiet_day_sends_only_the_short_no_news_email(caplog, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    sent, fake_send = _record_sends()

    with caplog.at_level("INFO"):
        results = run_daily(
            [_item(1)],
            dry_run=False,
            now=THURSDAY,
            send=fake_send,
            fetch_missing=False,
        )

    assert len(results) == 1
    assert results[0]["kind"] == "no-news"
    assert results[0]["sent"] is True
    assert results[0]["blocked"] is False
    assert len(sent) == 1
    body = sent[0].get_content()
    assert "No relevant news found in the last 24 hours." in body
    assert "Daily briefing" not in body
    assert "LangGraph" not in body
    assert "Item 1" not in body
    assert "sent kind=no-news" in caplog.text
    assert "item_count=0" in caplog.text
    assert body not in caplog.text


def test_market_state_email_is_built_for_sunday(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    briefing = market_state_email_for_sunday(now=SUNDAY, dry_run=True)
    assert briefing is not None
    assert briefing.kind == "market-state"
    assert briefing.claims
    assert market_state_email_for_sunday(now=THURSDAY, dry_run=True) is None

    sent, fake_send = _record_sends()
    daily = daily_briefing(load_sample_items(), dry_run=True)
    daily_result = deliver_briefing(
        daily,
        dry_run=False,
        now=SUNDAY,
        send=fake_send,
        fetch_missing=False,
    )
    market_result = deliver_briefing(
        briefing,
        dry_run=False,
        now=SUNDAY,
        send=fake_send,
        fetch_missing=False,
    )
    assert daily_result["sent"] is True
    assert market_result["sent"] is True
    assert [message["Subject"] for message in sent] == [
        f"Daily briefing — {TOPIC}",
        f"Market state — {TOPIC}",
    ]


def test_sunday_quiet_day_still_builds_market_state(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    sent, fake_send = _record_sends()
    sunday_market = market_state_email_for_sunday(now=SUNDAY, dry_run=True)
    monkeypatch.setattr(
        "personal_research_agent.pipeline.weekly_market_state",
        lambda *args, **kwargs: sunday_market,
    )
    results = run_daily(
        [],
        dry_run=False,
        now=SUNDAY,
        send=fake_send,
        fetch_missing=False,
    )
    assert [row["kind"] for row in results] == ["no-news", "market-state"]
    assert "No relevant news found" in sent[0].get_content()
    assert results[1]["briefing"].kind == "market-state"


def test_failed_market_state_evaluation_writes_report_and_does_not_send(
    caplog, monkeypatch, tmp_path: Path
):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    sent, fake_send = _record_sends()
    briefing = market_state_email_for_sunday(now=SUNDAY, dry_run=True)
    assert briefing is not None
    invented = "Invented market-state claim with no source."
    briefing.claims.append(
        Claim(text=invented, citation_url="https://example.com/invented")
    )
    briefing.body = "\n".join(
        f"- {claim.text} [{claim.citation_url}]" for claim in briefing.claims
    )
    report_path = tmp_path / "market-state-eval-report.json"
    monkeypatch.setattr(
        "personal_research_agent.pipeline.weekly_market_state",
        lambda *args, **kwargs: briefing,
    )
    monkeypatch.setattr(
        "personal_research_agent.pipeline.market_state_eval_report_path",
        lambda: report_path,
    )

    with caplog.at_level("INFO"):
        result = run_market_state(
            dry_run=False,
            now=SUNDAY,
            send=fake_send,
            fetch_missing=False,
        )

    assert result["blocked"] is True
    assert result["sent"] is False
    assert sent == []
    assert report_path.is_file()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["faithfulness_offline"] < 1.0
    match = [row for row in payload["statements"] if row["statement"] == invented]
    assert match
    assert match[0]["supported"] is False
    assert match[0]["reason"]
    assert "source_text" in match[0]
    for row in payload["statements"]:
        assert set(row) >= {"statement", "supported", "reason", "source_text"}
    assert "blocked" in caplog.text
    assert "kind=market-state" in caplog.text
    assert "evaluation_failed" in caplog.text
    assert "faithfulness_offline=" in caplog.text
    assert f"report={MARKET_STATE_EVAL_REPORT}" in caplog.text
    assert invented not in caplog.text


def test_live_market_state_command_sends_after_evaluation(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    sent, fake_send = _record_sends()
    sunday_market = market_state_email_for_sunday(now=SUNDAY, dry_run=True)
    monkeypatch.setattr(
        "personal_research_agent.pipeline.weekly_market_state",
        lambda *args, **kwargs: sunday_market,
    )
    result = run_market_state(
        dry_run=False,
        now=SUNDAY,
        send=fake_send,
        fetch_missing=False,
    )
    assert sunday_market is not None
    assert result["kind"] == "market-state"
    assert result["sent"] is True
    assert len(sent) == 1
    assert "Most used today" in sent[0].get_content()


def test_send_smtp_requires_host_and_recipient(monkeypatch):
    monkeypatch.delenv("SMTP_HOST", raising=False)
    monkeypatch.delenv("BRIEFING_TO", raising=False)
    message = EmailMessage()
    message.set_content("hello")
    try:
        send_smtp(message)
    except RuntimeError as exc:
        assert "SMTP_HOST" in str(exc)
        assert "password" not in str(exc).lower()
    else:
        raise AssertionError("send_smtp must require SMTP_HOST and BRIEFING_TO")


def test_dry_run_market_state_cli_prints_without_smtp(capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("SMTP_HOST", raising=False)
    monkeypatch.delenv("SMTP_PASSWORD", raising=False)

    def boom(*_args, **_kwargs):
        raise AssertionError("dry-run must not send email")

    monkeypatch.setattr("personal_research_agent.pipeline.send_smtp", boom)
    assert main(["market-state", "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "Market state" in printed
    assert "Most used today" in printed


def test_failed_cli_daily_returns_nonzero_when_blocked(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    briefing = Briefing(
        topic=TOPIC,
        kind="daily",
        items=[_item(1), _item(2)],
        claims=[Claim(text="Invented.", citation_url="https://example.com/invented")],
        body="- Invented. [https://example.com/invented]",
    )
    monkeypatch.setattr(
        "personal_research_agent.pipeline.daily_briefing",
        lambda *args, **kwargs: briefing,
    )
    monkeypatch.setattr(
        "personal_research_agent.pipeline.send_smtp",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("blocked briefing must not send")
        ),
    )
    monkeypatch.setattr("personal_research_agent.pipeline.is_sunday", lambda now=None: False)
    monkeypatch.setattr(
        "personal_research_agent.pipeline.run_evaluation",
        lambda *args, **kwargs: {"faithfulness_offline": 0.0},
    )
    assert main(["daily"]) == 1
