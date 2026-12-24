"""CLI: daily, market-state, evaluate. --dry-run needs no API key."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import pipeline
from .briefing import render


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from .env without overriding the process environment."""
    env_path = path or (project_root() / ".env")
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        os.environ[key] = value.strip().strip("'").strip('"')


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="personal-research-agent")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("daily", "market-state", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--dry-run", action="store_true")
        if name == "evaluate":
            p.add_argument(
                "--report",
                type=Path,
                help="Write a per-statement evaluation report to this JSON path.",
            )
    args = parser.parse_args(argv)

    if args.command == "daily":
        if args.dry_run:
            briefing = pipeline.daily_briefing(
                pipeline.load_sample_items(),
                dry_run=True,
            )
        else:
            briefing = pipeline.daily_briefing()
        print(render(briefing), end="")
    elif args.command == "market-state":
        briefing = pipeline.weekly_market_state(dry_run=args.dry_run)
        print(render(briefing), end="")
    elif args.command == "evaluate":
        briefing = pipeline.daily_briefing(
            pipeline.load_sample_items(),
            dry_run=True,
        )
        print(
            json.dumps(
                pipeline.run_evaluation(
                    briefing,
                    dry_run=args.dry_run,
                    report_path=args.report,
                    fetch_missing=not args.dry_run,
                ),
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
