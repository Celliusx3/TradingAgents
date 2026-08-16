#!/usr/bin/env python3
"""Run one TradingAgents analysis non-interactively.

The packaged ``tradingagents`` command prompts a human for the ticker, date,
analysts, and depth, so it can't be driven by a script or an agent. This takes all
of those as flags instead.

    python scripts/analyze.py --ticker NVDA --date 2026-01-15 --json

stdout carries the result only (JSON with ``--json``), so it can be piped or parsed.
Progress and errors go to stderr.

Exit codes:
    0  analysis completed
    1  the analysis itself failed (vendor, LLM, or network error)
    2  bad input (unknown analyst, malformed date, missing ticker)
    3  a run for this ticker and date is already in flight
    4  the configured provider's API key is not set
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path

# Allow running as `python scripts/analyze.py` from a source checkout without an
# editable install on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cli.utils import detect_asset_type, normalize_ticker_symbol  # noqa: E402
from tradingagents.default_config import DEFAULT_CONFIG  # noqa: E402
from tradingagents.llm_clients.api_key_env import get_api_key_env  # noqa: E402
from tradingagents.runner import (  # noqa: E402
    ANALYST_KEYS,
    AnalysisError,
    build_config,
    resolve_analysts,
    resolve_date,
    run_analysis,
)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_BAD_INPUT = 2
EXIT_ALREADY_RUNNING = 3
EXIT_NO_API_KEY = 4

logger = logging.getLogger("analyze")


def lock_dir() -> Path:
    """Directory holding in-flight run locks.

    Derived from the configured cache dir so a redirected
    ``TRADINGAGENTS_CACHE_DIR`` (Docker, CI) takes the locks with it.
    """
    return Path(DEFAULT_CONFIG["data_cache_dir"]) / "runs"


def _pid_alive(pid: int) -> bool:
    """Whether ``pid`` is a live process. Signal 0 checks without delivering."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by someone else
    return True


@contextmanager
def run_lock(ticker: str, date: str):
    """Hold an exclusive lock for one (ticker, date) pair.

    A single analysis is 15-25 real LLM calls. An agent that retries because the
    command "looked stuck" would otherwise pay twice. A lock left behind by a
    killed process is detected via its PID and reclaimed.
    """
    directory = lock_dir()
    directory.mkdir(parents=True, exist_ok=True)
    # Ticker is already canonical here, but it can contain path-hostile characters
    # (`GC=F`, `BTC-USD`), so flatten it for the filename.
    safe = "".join(c if c.isalnum() else "_" for c in f"{ticker}_{date}")
    path = directory / f"{safe}.lock"

    if path.exists():
        try:
            holder = json.loads(path.read_text(encoding="utf-8"))
            pid = int(holder.get("pid", -1))
        except (OSError, ValueError, TypeError):
            pid = -1  # unreadable lock: treat as stale
        if pid > 0 and _pid_alive(pid):
            raise SystemExit(
                _fail(
                    f"An analysis for {ticker} on {date} is already running "
                    f"(pid {pid}). Wait for it to finish, or kill that process.",
                    EXIT_ALREADY_RUNNING,
                )
            )
        logger.warning("Reclaiming stale lock from pid %s", pid)
        path.unlink(missing_ok=True)

    path.write_text(
        json.dumps({"pid": os.getpid(), "ticker": ticker, "date": date}),
        encoding="utf-8",
    )
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def require_api_key(provider: str) -> None:
    """Exit early when the provider's API key is absent.

    Failing here costs nothing; failing on the first LLM call happens after the
    graph is built and the data layer has already made network requests.
    """
    env_var = get_api_key_env(provider)
    if env_var is None:
        return  # bedrock (AWS credential chain), ollama (no auth), or unknown
    try:
        from tradingagents.llm_clients.openai_client import OPENAI_COMPATIBLE_PROVIDERS

        spec = OPENAI_COMPATIBLE_PROVIDERS.get(provider.lower())
        if spec is not None and spec.key_optional:
            return  # keyless local servers
    except ImportError:
        pass
    if not os.environ.get(env_var):
        raise SystemExit(
            _fail(
                f"{env_var} is not set, which provider {provider!r} requires. "
                f"Export it or add it to .env, then retry.",
                EXIT_NO_API_KEY,
            )
        )


def _fail(message: str, code: int) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="analyze",
        description="Run one TradingAgents analysis non-interactively.",
    )
    parser.add_argument(
        "--ticker", required=True,
        help="Symbol to analyze (NVDA, 0700.HK, BTC-USD, XAUUSD, ...)",
    )
    parser.add_argument(
        "--date", default=None,
        help="Analysis date as YYYY-MM-DD. Defaults to today.",
    )
    parser.add_argument(
        "--analysts", default=None,
        help=(
            "Comma-separated subset of: "
            + ", ".join(ANALYST_KEYS)
            + " ('sentiment' also accepted for 'social'). Defaults to all."
        ),
    )
    parser.add_argument(
        "--depth", type=int, default=1,
        help="Debate and risk rounds (default 1). Each increment adds LLM calls.",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Print the result as JSON instead of human-readable text.",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress progress logging on stderr.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,  # keep stdout clean for the result
    )

    analysts = (
        [a for a in (part.strip() for part in args.analysts.split(",")) if a]
        if args.analysts
        else None
    )

    # Validate every argument before anything else, so a typo is reported as a
    # typo rather than masked by a missing-key or already-running error. Also
    # canonicalizes the ticker so the lock key matches what actually gets
    # analyzed (btcusd and BTC-USD are one instrument).
    try:
        if not str(args.ticker).strip():
            raise AnalysisError("A ticker is required.")
        ticker = normalize_ticker_symbol(args.ticker)
        date = resolve_date(args.date)
        build_config(args.depth)
        resolve_analysts(analysts, detect_asset_type(ticker))
    except AnalysisError as exc:
        return _fail(str(exc), EXIT_BAD_INPUT)

    require_api_key(DEFAULT_CONFIG["llm_provider"])

    with run_lock(ticker, date):
        try:
            result = run_analysis(
                ticker=ticker,
                date=date,
                analysts=analysts,
                depth=args.depth,
            )
        except AnalysisError as exc:
            return _fail(str(exc), EXIT_BAD_INPUT)
        except KeyboardInterrupt:
            return _fail("Interrupted.", EXIT_FAILED)
        except Exception as exc:  # noqa: BLE001 — report, don't traceback at the agent
            logger.debug("Analysis failed", exc_info=True)
            return _fail(f"{type(exc).__name__}: {exc}", EXIT_FAILED)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"{result['ticker']} on {result['date']}: {result['rating']}")
        print(f"Reports: {result['report_dir']}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
