# TradingAgents — notes for agents

A multi-agent stock-analysis pipeline. One run analyzes one ticker on one date and
produces a rating plus a tree of markdown reports.

For how the system actually works — the agent graph, the data layer, the provider
abstraction — read [docs/how-it-works.md](docs/how-it-works.md).

## Running an analysis

```bash
python scripts/analyze.py --ticker NVDA --date 2026-01-15 --json
```

| Flag | Meaning |
|---|---|
| `--ticker` | required; `NVDA`, `0700.HK`, `BTC-USD`, `btcusd`, `XAUUSD` all work |
| `--date` | `YYYY-MM-DD`, defaults to today; future dates are rejected |
| `--analysts` | comma-separated subset of `market,social,news,fundamentals` (`sentiment` also works for `social`); defaults to all |
| `--depth` | debate and risk rounds, default 1; each increment adds LLM calls |
| `--json` | print the result as JSON instead of a summary line |

**Run it in the background and report when it finishes.** A run takes 3–8 minutes —
analysts execute sequentially and there is no parallelism in the graph — and costs
15–25 real LLM API calls.

**Never launch it twice for the same ticker and date.** The script refuses duplicates
(exit code 3), but a duplicate attempt still means something upstream went wrong.
If it seems stuck, it is almost certainly still working; check the stderr progress log
rather than restarting.

**Cheapest useful run**, for smoke-testing a change: `--analysts market --depth 1`.

### Reading the output

stdout carries only the result; stderr carries progress logging. With `--json`:

```json
{
  "ticker": "NVDA", "date": "2026-01-15", "rating": "Overweight",
  "report_dir": "/Users/.../reports/NVDA_20260115_101500",
  "complete_report": ".../complete_report.md"
}
```

`rating` is one of Buy / Overweight / Hold / Underweight / Sell.

**Read individual sections rather than the whole tree.** `complete_report.md` is every
analyst's full output concatenated — tens of KB. The tree is split so you don't have to:

```
1_analysts/{market,sentiment,news,fundamentals}.md
2_research/{bull,bear,manager}.md
3_trading/trader.md
4_risk/{aggressive,conservative,neutral}.md
5_portfolio/decision.md          <- the final call, usually the only one you need
complete_report.md               <- all of the above concatenated
```

A section file only exists if that agent produced output, so check before reading.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | completed |
| 1 | the analysis failed (vendor, LLM, or network) |
| 2 | bad input — fix the arguments |
| 3 | a run for this ticker and date is already in flight |
| 4 | the configured provider's API key is not set |

## Configuration

Provider and models come from `TRADINGAGENTS_*` environment variables or `.env`; see
`tradingagents/default_config.py`. DeepSeek is the cheapest supported provider and the
repo already carries its tool-calling workarounds:

```bash
TRADINGAGENTS_LLM_PROVIDER=deepseek
TRADINGAGENTS_QUICK_THINK_LLM=deepseek-v4-flash   # analysts + all debate turns
TRADINGAGENTS_DEEP_THINK_LLM=deepseek-v4-pro      # research manager + portfolio manager
```

The quick model dominates cost — it runs every analyst and every debate turn. The deep
model is used by only two nodes.

## Working on this repo

- Tests: `pytest -q`. Everything runs on mocks; no test spends API credit.
- Lint: `ruff check .` — the repo is clean under the strict rule set, keep it that way.
- This is a fork of `TauricResearch/TradingAgents`. `upstream` is wired, so
  `git pull upstream main` brings in their changes.
- `tradingagents/runner.py` is the headless entry point. Prefer extending it over
  reaching into `cli/main.py`, which is interactive-only and bypasses `propagate()`.
