"""CLI: daily, market-state, evaluate. --dry-run needs no API key."""

from __future__ import annotations

import argparse
import json
import sys

from . import pipeline
from .briefing import render


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="personal-research-agent")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("daily", "market-state", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "daily":
        if args.dry_run:
            briefing = pipeline.daily_briefing(pipeline.load_sample_items())
        else:
            briefing = pipeline.daily_briefing()
        print(render(briefing), end="")
    elif args.command == "market-state":
        print(render(pipeline.weekly_market_state()), end="")
    elif args.command == "evaluate":
        briefing = pipeline.daily_briefing(pipeline.load_sample_items())
        print(json.dumps(pipeline.run_evaluation(briefing), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
