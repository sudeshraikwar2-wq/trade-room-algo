"""Unified CLI entrypoint for The Trade Room Algo (backtest | paper | alert | live)."""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from core.execution_engine import (
    load_profile,
    run_alert_cycle,
    run_backtest_mode,
    run_live_mode,
    run_paper_mode,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="The Trade Room (@thetraderoomsss) Modular Scalping & Alert Engine"
    )
    parser.add_argument(
        "--mode",
        choices=["backtest", "paper", "alert", "live"],
        default="backtest",
        help="Execution mode (default: backtest)",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Profile name in config/profiles.json (default: ACTIVE_PROFILE in .env)",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Optional historical OHLCV CSV file for backtest or paper mode",
    )
    parser.add_argument(
        "--equity",
        type=float,
        default=None,
        help="Starting account equity (default: profile default_equity, e.g. 500.0)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Send a live Telegram test alert in --mode alert",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    profile = load_profile(args.profile)
    equity = args.equity if args.equity is not None else float(profile.get("default_equity", 500.0))

    if args.mode == "backtest":
        return run_backtest_mode(profile=profile, csv_path=args.csv, equity=equity)
    if args.mode == "paper":
        return run_paper_mode(profile=profile, csv_path=args.csv, equity=equity)
    if args.mode == "alert":
        return run_alert_cycle(profile=profile, test_mode=args.test, equity=equity)
    if args.mode == "live":
        return run_live_mode(profile=profile)
    return 1


if __name__ == "__main__":
    sys.exit(main())
