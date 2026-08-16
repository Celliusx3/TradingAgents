"""The headless runner must make the same choices the interactive CLI makes.

``tradingagents/runner.py`` is what agents and scripts call instead of the
questionary-driven CLI, so it has to reproduce the CLI's symbol normalization,
crypto analyst filtering, depth-to-rounds mapping, and env precedence — without
any of the prompting.

Every test here mocks ``TradingAgentsGraph`` so no LLM or vendor call is made.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from cli.models import AssetType
from tradingagents.runner import (
    ANALYST_KEYS,
    AnalysisError,
    build_config,
    resolve_analysts,
    resolve_date,
    run_analysis,
)


@pytest.fixture()
def mock_graph():
    """Patch TradingAgentsGraph so run_analysis executes without any API call."""
    with patch("tradingagents.runner.TradingAgentsGraph") as graph_cls:
        instance = MagicMock()
        instance.propagate.return_value = ({"final_trade_decision": "..."}, "Buy")
        instance.save_reports.return_value = Path("/tmp/reports/RUN/complete_report.md")
        graph_cls.return_value = instance
        yield graph_cls, instance


# --- symbol normalization: must match what the data path will actually price ---

@pytest.mark.unit
@pytest.mark.parametrize("raw,expected", [
    ("btcusd", "BTC-USD"),
    ("BTC-USDT", "BTC-USD"),
    ("xauusd", "GC=F"),
    ("nvda", "NVDA"),
    ("0700.HK", "0700.HK"),
])
def test_ticker_is_canonicalized(mock_graph, raw, expected):
    _, instance = mock_graph
    result = run_analysis(raw, date="2026-01-15", analysts=["market"])
    assert result["ticker"] == expected
    # The graph must receive the canonical symbol, not the user's spelling.
    assert instance.propagate.call_args.args[0] == expected


@pytest.mark.unit
def test_requested_ticker_recorded_only_when_changed(mock_graph):
    changed = run_analysis("btcusd", date="2026-01-15", analysts=["market"])
    assert changed["requested_ticker"] == "btcusd"
    unchanged = run_analysis("NVDA", date="2026-01-15", analysts=["market"])
    assert "requested_ticker" not in unchanged


# --- crypto must drop the fundamentals analyst (a coin has no financials) ---

@pytest.mark.unit
def test_crypto_drops_fundamentals_analyst():
    kept = resolve_analysts(None, AssetType.CRYPTO)
    assert "fundamentals" not in kept
    assert kept == ["market", "social", "news"]


@pytest.mark.unit
def test_stock_keeps_all_analysts():
    assert resolve_analysts(None, AssetType.STOCK) == list(ANALYST_KEYS)


@pytest.mark.unit
def test_crypto_run_passes_filtered_analysts(mock_graph):
    graph_cls, instance = mock_graph
    result = run_analysis("BTC-USD", date="2026-01-15")
    assert "fundamentals" not in result["analysts"]
    assert graph_cls.call_args.args[0] == result["analysts"]
    assert instance.propagate.call_args.args[2] == "crypto"


@pytest.mark.unit
def test_crypto_with_only_fundamentals_is_an_error():
    with pytest.raises(AnalysisError, match="No analysts remain"):
        resolve_analysts(["fundamentals"], AssetType.CRYPTO)


# --- analyst naming: accept the user-facing name, reject typos loudly ---

@pytest.mark.unit
def test_sentiment_is_accepted_as_alias_for_social():
    assert resolve_analysts(["sentiment"], AssetType.STOCK) == ["social"]


@pytest.mark.unit
def test_unknown_analyst_raises_with_valid_options():
    with pytest.raises(AnalysisError, match="Unknown analyst"):
        resolve_analysts(["technicals"], AssetType.STOCK)


@pytest.mark.unit
def test_analysts_return_canonical_order_regardless_of_input_order():
    assert resolve_analysts(
        ["fundamentals", "news", "market"], AssetType.STOCK
    ) == ["market", "news", "fundamentals"]


@pytest.mark.unit
def test_duplicate_analysts_collapse():
    assert resolve_analysts(["market", "market"], AssetType.STOCK) == ["market"]


# --- depth maps to BOTH round counts, and env still wins ---

@pytest.mark.unit
@pytest.mark.parametrize("depth", [1, 3, 5])
def test_depth_sets_both_round_counts(depth):
    config = build_config(depth)
    assert config["max_debate_rounds"] == depth
    assert config["max_risk_discuss_rounds"] == depth


@pytest.mark.unit
def test_env_override_beats_depth(monkeypatch):
    """An explicit TRADINGAGENTS_* round count outranks the depth argument.

    DEFAULT_CONFIG applies the env overlay at import time, so the realistic setup
    is "env var set AND DEFAULT_CONFIG already carries its value". build_config
    must leave that alone (mirrors cli/main.py:_build_run_config).

    Patched rather than reloaded: reloading the module would rebind AnalysisError
    to a new class object and break every later test's `pytest.raises`.
    """
    import tradingagents.runner as runner

    monkeypatch.setenv("TRADINGAGENTS_MAX_DEBATE_ROUNDS", "7")
    overlaid = dict(runner.DEFAULT_CONFIG, max_debate_rounds=7)
    with patch.object(runner, "DEFAULT_CONFIG", overlaid):
        config = runner.build_config(2)
    assert config["max_debate_rounds"] == 7        # env wins
    assert config["max_risk_discuss_rounds"] == 2  # not set in env, depth wins


@pytest.mark.unit
def test_config_overrides_win_over_depth():
    config = build_config(2, {"max_debate_rounds": 9, "llm_provider": "deepseek"})
    assert config["max_debate_rounds"] == 9
    assert config["llm_provider"] == "deepseek"


@pytest.mark.unit
@pytest.mark.parametrize("bad", [0, -1, True, "two", 1.5])
def test_invalid_depth_rejected(bad):
    with pytest.raises(AnalysisError):
        build_config(bad)


# --- dates ---

@pytest.mark.unit
def test_date_defaults_to_today():
    from datetime import datetime
    assert resolve_date(None) == datetime.now().strftime("%Y-%m-%d")


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["15-01-2026", "2026/01/15", "tomorrow", ""])
def test_malformed_date_rejected(bad):
    with pytest.raises(AnalysisError, match="YYYY-MM-DD"):
        resolve_date(bad)


@pytest.mark.unit
def test_future_date_rejected():
    with pytest.raises(AnalysisError, match="future"):
        resolve_date("2099-01-01")


# --- the result must stay small: it is handed to an agent's context ---

@pytest.mark.unit
def test_result_is_compact_and_excludes_graph_state(mock_graph):
    _, instance = mock_graph
    # A realistically huge final_state — this must not reach the caller.
    instance.propagate.return_value = (
        {"market_report": "x" * 50_000, "final_trade_decision": "y" * 20_000},
        "Overweight",
    )
    result = run_analysis("NVDA", date="2026-01-15", analysts=["market"])

    assert set(result) == {
        "ticker", "date", "asset_type", "analysts", "depth",
        "rating", "report_dir", "complete_report",
    }
    assert result["rating"] == "Overweight"
    assert len(str(result)) < 1000
    assert "market_report" not in result


@pytest.mark.unit
def test_reports_are_written(mock_graph):
    _, instance = mock_graph
    result = run_analysis("NVDA", date="2026-01-15", analysts=["market"])
    instance.save_reports.assert_called_once()
    assert result["complete_report"].endswith("complete_report.md")
    assert result["report_dir"].endswith("/RUN")


@pytest.mark.unit
def test_empty_ticker_rejected():
    with pytest.raises(AnalysisError, match="ticker is required"):
        run_analysis("   ")
