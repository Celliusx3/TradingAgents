"""Headless entry point: run one analysis without the interactive CLI.

``cli/main.py`` can only be driven by a human — it prompts for the ticker, date,
analysts, and research depth, then renders a live terminal dashboard. This module
does the same work with those choices passed as arguments, so an agent or a script
can run an analysis and read back a small result.

It deliberately goes through :meth:`TradingAgentsGraph.propagate` rather than
streaming the graph the way the CLI does. ``propagate()`` is the path that resolves
pending memory-log entries, injects past context, and honors checkpoint resume; the
CLI skips all three (see ``docs/how-it-works.md`` §11).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any

from cli.models import AnalystType, AssetType
from cli.utils import (
    detect_asset_type,
    filter_analysts_for_asset_type,
    normalize_ticker_symbol,
)
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.analyst_execution import ANALYST_NODE_SPECS
from tradingagents.graph.trading_graph import TradingAgentsGraph

logger = logging.getLogger(__name__)

# Canonical execution order, taken from the graph layer's own spec table so this
# module can't drift from the nodes the graph actually registers.
ANALYST_KEYS: tuple[str, ...] = tuple(ANALYST_NODE_SPECS)

# The analyst whose wire key is "social" is presented everywhere as the Sentiment
# Analyst (renamed in v0.2.5). Accept the user-facing name so callers aren't forced
# to know the legacy key.
_ANALYST_ALIASES = {"sentiment": "social"}

_DATE_FORMAT = "%Y-%m-%d"


class AnalysisError(ValueError):
    """A user-correctable problem: bad ticker, unknown analyst, malformed date.

    Distinct from the exceptions the pipeline itself raises (vendor failures, LLM
    errors) so callers can report these as usage mistakes rather than crashes.
    """


def resolve_date(date: str | None) -> str:
    """Validate a ``YYYY-MM-DD`` analysis date, defaulting to today."""
    if date is None:
        return datetime.now().strftime(_DATE_FORMAT)
    try:
        parsed = datetime.strptime(str(date).strip(), _DATE_FORMAT)
    except (TypeError, ValueError) as exc:
        raise AnalysisError(
            f"Date must be in YYYY-MM-DD format, got {date!r}"
        ) from exc
    # A future date has no price data to analyze; the look-ahead filters would
    # leave the analysts with nothing and they would report "unavailable".
    if parsed.date() > datetime.now().date():
        raise AnalysisError(
            f"Analysis date {parsed.strftime(_DATE_FORMAT)} is in the future; "
            "market data only exists up to today."
        )
    return parsed.strftime(_DATE_FORMAT)


def resolve_analysts(
    analysts: Iterable[str] | None, asset_type: AssetType
) -> list[str]:
    """Normalize analyst names to wire keys in canonical execution order.

    ``None`` selects all analysts. Crypto drops the Fundamentals analyst via the
    existing :func:`cli.utils.filter_analysts_for_asset_type`, since company
    financials don't exist for a coin.
    """
    if analysts is None:
        requested = list(ANALYST_KEYS)
    else:
        requested = []
        for raw in analysts:
            key = _ANALYST_ALIASES.get(str(raw).strip().lower(), str(raw).strip().lower())
            if key not in ANALYST_KEYS:
                valid = ", ".join(ANALYST_KEYS)
                raise AnalysisError(
                    f"Unknown analyst {raw!r}. Valid analysts: {valid} "
                    f"(or 'sentiment' for 'social')."
                )
            if key not in requested:
                requested.append(key)
        if not requested:
            raise AnalysisError("At least one analyst must be selected.")

    kept = filter_analysts_for_asset_type(
        [AnalystType(key) for key in requested], asset_type
    )
    keys = [analyst.value for analyst in kept]
    dropped = [key for key in requested if key not in keys]
    if dropped:
        logger.info(
            "Dropped %s for asset type %s", ", ".join(dropped), asset_type.value
        )
    if not keys:
        raise AnalysisError(
            f"No analysts remain for asset type {asset_type.value!r} after "
            f"filtering {', '.join(requested)}."
        )
    # Canonical order, not the order the caller happened to pass.
    return [key for key in ANALYST_KEYS if key in keys]


def build_config(
    depth: int, config_overrides: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Assemble the run config, honoring the same env precedence as the CLI.

    ``depth`` drives both round counts, but an explicit ``TRADINGAGENTS_*`` env var
    wins over it — mirroring ``cli/main.py:_build_run_config``. ``config_overrides``
    is applied last, because a programmatic caller passing a key explicitly is more
    specific than an ambient environment variable.
    """
    if isinstance(depth, bool) or not isinstance(depth, int):
        raise AnalysisError(f"depth must be an integer, got {depth!r}")
    if depth < 1:
        raise AnalysisError(f"depth must be >= 1, got {depth}")

    config = DEFAULT_CONFIG.copy()
    if not os.environ.get("TRADINGAGENTS_MAX_DEBATE_ROUNDS"):
        config["max_debate_rounds"] = depth
    if not os.environ.get("TRADINGAGENTS_MAX_RISK_ROUNDS"):
        config["max_risk_discuss_rounds"] = depth
    if config_overrides:
        config.update(config_overrides)
    return config


def run_analysis(
    ticker: str,
    date: str | None = None,
    analysts: Iterable[str] | None = None,
    depth: int = 1,
    config_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one full analysis and return a compact result.

    Args:
        ticker: Any symbol the data layer can normalize (``NVDA``, ``0700.HK``,
            ``btcusd`` -> ``BTC-USD``, ``XAUUSD`` -> ``GC=F``).
        date: Analysis date as ``YYYY-MM-DD``. Defaults to today.
        analysts: Subset of ``market``, ``social``/``sentiment``, ``news``,
            ``fundamentals``. ``None`` runs all of them.
        depth: Debate and risk-discussion rounds. Each increment adds LLM calls.
        config_overrides: Extra ``DEFAULT_CONFIG`` keys (e.g. ``llm_provider``).

    Returns:
        A small dict — ticker, date, asset type, analysts, depth, rating, and
        report paths. Deliberately **not** the full graph state: that holds every
        analyst report and would be tens of KB of markdown, which is the wrong
        thing to hand back to an agent. Read specific files under ``report_dir``
        instead.

    Raises:
        AnalysisError: For user-correctable input problems.
    """
    if not str(ticker).strip():
        raise AnalysisError("A ticker is required.")

    canonical = normalize_ticker_symbol(ticker)
    asset_type = detect_asset_type(canonical)
    trade_date = resolve_date(date)
    analyst_keys = resolve_analysts(analysts, asset_type)
    config = build_config(depth, config_overrides)

    logger.info(
        "Analyzing %s (%s) on %s with analysts=%s depth=%s",
        canonical, asset_type.value, trade_date, ",".join(analyst_keys), depth,
    )

    graph = TradingAgentsGraph(analyst_keys, config=config)
    final_state, rating = graph.propagate(canonical, trade_date, asset_type.value)
    complete_report = graph.save_reports(final_state, canonical)

    result: dict[str, Any] = {
        "ticker": canonical,
        "date": trade_date,
        "asset_type": asset_type.value,
        "analysts": analyst_keys,
        "depth": depth,
        "rating": rating,
        "report_dir": str(complete_report.parent),
        "complete_report": str(complete_report),
    }
    requested = str(ticker).strip()
    if requested.upper() != canonical.upper():
        result["requested_ticker"] = requested
    return result
