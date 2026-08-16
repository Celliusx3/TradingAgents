# TradingAgents — How It Works

A walkthrough of the architecture, control flow, and data plumbing of this repository
(`tradingagents` v0.3.1). Written from the source, not the marketing README.

---

## 1. What it is in one paragraph

TradingAgents simulates a trading desk as a **LangGraph state machine** whose nodes are
LLM-backed agents. A run takes one ticker + one analysis date, walks four research analysts
(market/sentiment/news/fundamentals), feeds their reports into a bull-vs-bear debate, has a
Research Manager arbitrate, a Trader turn that into a transaction proposal, three risk analysts
argue about it, and a Portfolio Manager issue a final 5-tier rating. Everything the agents "know"
about the market comes from real vendor APIs (Yahoo Finance, Alpha Vantage, FRED, Polymarket,
StockTwits, Reddit) routed through a pluggable vendor layer. Output is a tree of markdown reports
plus a one-word rating.

**It is a research scaffold, not a trading system.** Nothing places orders; there is no broker
integration, no position sizing engine, and no backtester wired to the graph (backtrader is a
declared dependency but unused by the pipeline).

---

## 2. Repository map

```
tradingagents/
  graph/            LangGraph orchestration — the actual control flow
  agents/           The agent nodes (prompts + state transitions)
    analysts/       market, sentiment, news, fundamentals
    researchers/    bull, bear
    managers/       research_manager, portfolio_manager
    risk_mgmt/      aggressive, conservative, neutral debators
    trader/         trader
    utils/          @tool definitions, memory log, structured-output helpers
    schemas.py      Pydantic output schemas + markdown renderers
  dataflows/        Vendor implementations + the routing layer
  llm_clients/      Provider abstraction (OpenAI-compatible registry + native clients)
  default_config.py Single config dict + TRADINGAGENTS_* env overrides
  reporting.py      Markdown report-tree writer
cli/                Rich/Typer interactive terminal UI
tests/              56 pytest files, run in CI on py3.10–3.13
```

Roughly 10k lines of Python across `tradingagents/` + `cli/`.

---

## 3. The graph: node-by-node control flow

Built in [`tradingagents/graph/setup.py`](../tradingagents/graph/setup.py) as a
`StateGraph(AgentState)`.

```
START
  │
  ├─► Market Analyst ──┐            (repeat per selected analyst, in fixed order)
  │      ▲             │ tool_calls?
  │      └── tools_market ◄─ yes
  │                    │ no
  │             Msg Clear Market
  │                    │
  ├─► Sentiment Analyst → tools_social → Msg Clear Sentiment
  ├─► News Analyst      → tools_news   → Msg Clear News
  ├─► Fundamentals      → tools_fund   → Msg Clear Fundamentals
  │
  ▼
Bull Researcher ⇄ Bear Researcher    (loop until count ≥ 2 × max_debate_rounds)
  │
  ▼
Research Manager  ──►  Trader
                          │
                          ▼
        Aggressive → Conservative → Neutral   (cycle until count ≥ 3 × max_risk_discuss_rounds)
                          │
                          ▼
                 Portfolio Manager ──► END
```

### 3.1 Analyst phase (sequential, tool-calling)

Each analyst is registered as **three** nodes: the agent, its `ToolNode`, and a "Msg Clear" node.

- The agent node builds a prompt, binds its tools, and calls the LLM.
- `ConditionalLogic.should_continue_<key>` inspects `messages[-1].tool_calls`. If the model asked
  for tools → route to the ToolNode → route back to the agent. This is the standard ReAct loop.
- When the model finally answers with no tool calls, its content becomes the analyst's report
  (`market_report`, `sentiment_report`, `news_report`, `fundamentals_report`) and control moves to
  the Msg Clear node.
- `create_msg_delete()` emits `RemoveMessage` for every message, then injects a fresh
  instrument-anchored `HumanMessage`. This is why analysts don't inherit each other's tool chatter —
  each analyst starts with a clean message list but the shared `AgentState` report fields persist.
  The placeholder is deliberately *not* the string `"Continue"`, because some OpenAI-compatible
  providers took that literally as the task.

Analysts run **sequentially, not in parallel**. Wall-clock cost is the sum of all four.

### 3.2 Research debate

`Bull Researcher` and `Bear Researcher` alternate. Both receive all four analyst reports plus the
running debate transcript and the opponent's last argument. Routing
([`conditional_logic.py`](../tradingagents/graph/conditional_logic.py)):

```python
if count >= 2 * max_debate_rounds:            return "Research Manager"
if current_response.startswith("Bull"):        return "Bear Researcher"
return "Bull Researcher"
```

With the default `max_debate_rounds = 1` that is exactly **two LLM turns** — one bull, one bear.
Research depth in the CLI sets this value (and the risk round count) directly.

`Research Manager` reads the transcript and emits a structured `ResearchPlan`
(recommendation + rationale + strategic actions) using the deep-think model.

### 3.3 Trader

Takes only the Research Manager's plan (not the raw analyst reports) and produces a
`TraderProposal` — a 3-tier Buy/Hold/Sell direction with concrete execution notes. It writes an
`AIMessage` back into `messages` so the CLI can display it.

### 3.4 Risk debate

Three debators cycle Aggressive → Conservative → Neutral, each re-reading all four analyst reports
plus the trader's proposal plus the running risk transcript. Routing terminates at
`count >= 3 * max_risk_discuss_rounds` — default one pass through all three.

### 3.5 Portfolio Manager

The only node that sees *everything*: research plan, trader proposal, risk transcript, and
`past_context` (the memory log). Emits a structured `PortfolioDecision` rendered to markdown with a
`**Rating**: X` header. That markdown is `final_trade_decision`, the run's primary artifact.

### 3.6 Router crash-safety

Both conditional edges use *complete* path maps (`DEBATE_PATH_MAP`, `RISK_ANALYSIS_PATH_MAP`)
listing every possible router return value. The routers key off string prefixes of speaker labels,
which are prompt/i18n-sensitive; a full path map means a drifted label can't crash LangGraph with a
missing edge mid-run.

---

## 4. State

[`AgentState`](../tradingagents/agents/utils/agent_states.py) extends LangGraph's `MessagesState`:

| Field | Written by | Read by |
|---|---|---|
| `company_of_interest`, `trade_date`, `asset_type` | initial state | everyone |
| `instrument_context` | resolved once at run start | every agent |
| `market/sentiment/news/fundamentals_report` | analysts | researchers, risk debators |
| `investment_debate_state` | bull/bear/research manager | debate router |
| `investment_plan` | Research Manager | Trader, PM |
| `trader_investment_plan` | Trader | risk debators, PM |
| `risk_debate_state` | three debators + PM | risk router |
| `final_trade_decision` | Portfolio Manager | memory log, reports, signal processor |
| `past_context` | memory log at run start | Portfolio Manager only |

`InvestDebateState` and `RiskDebateState` are TypedDicts carrying per-speaker transcripts, the
latest response, a `count`, and the judge's decision. Agents return a **whole replacement dict**
for these, so every node must copy forward the keys it doesn't change — a pattern worth knowing
before editing an agent.

---

## 5. Two grounding mechanisms (the anti-hallucination layer)

These are the most interesting design decisions in the codebase.

### 5.1 Deterministic instrument identity

`resolve_instrument_identity(ticker)` in
[`agent_utils.py`](../tradingagents/agents/utils/agent_utils.py) does a cached (`lru_cache(256)`)
yfinance `.info` lookup and extracts company name, sector, industry, exchange. That is baked into a
context string injected into **every** agent prompt:

> Resolved identity: Company: NVIDIA Corporation; Business classification: Technology /
> Semiconductors… Do not substitute a different company or ticker unless a tool result explicitly
> disproves this resolved identity.

It exists because agents were pattern-matching the price chart to an invented company narrative,
which then cascaded through every downstream node. It **fails open**: no network, rate limit, or
unknown ticker → `{}` and the run continues with ticker-only context.

### 5.2 Verified market snapshot

[`market_data_validator.py`](../tradingagents/dataflows/market_data_validator.py) computes, with no
LLM involved, the latest OHLCV row on or before the analysis date, a fixed 11-indicator set, and
recent closes. It is exposed as the `get_verified_market_snapshot` tool, and the market analyst's
prompt requires calling it before writing the report and treating it as source of truth for any
exact numeric claim — flagging discrepancies rather than reconciling them silently.

Related: `load_ohlcv` filters look-ahead rows past `curr_date` and the validator re-applies the
cutoff defensively, so backtest-style historical dates don't leak future prices.

---

## 6. Data layer

### 6.1 Tools → router → vendors

Agent-facing tools are thin `@tool` wrappers (`core_stock_tools.py`, `news_data_tools.py`,
`fundamental_data_tools.py`, `macro_data_tools.py`, `prediction_markets_tools.py`,
`technical_indicators_tools.py`). Each calls
`route_to_vendor("<method>", *args)` in [`interface.py`](../tradingagents/dataflows/interface.py).

The router resolves a vendor chain from config with **tool-level overriding category-level**:

```python
"data_vendors": {
    "core_stock_apis": "yfinance",       # alpha_vantage | yfinance
    "technical_indicators": "yfinance",
    "fundamental_data": "yfinance",
    "news_data": "yfinance",
    "macro_data": "fred",                # needs FRED_API_KEY
    "prediction_markets": "polymarket",  # keyless
},
"tool_vendors": { "get_stock_data": "alpha_vantage" },  # wins over the category
```

The configured list **is** the chain — there is no silent fallback to vendors you didn't pick
(a deliberate fix for cross-vendor inconsistency). Write `"yfinance,alpha_vantage"` for ordered
fallback; `"default"` means "try all available".

### 6.2 Failure taxonomy

The router distinguishes four outcomes, and this is where most of its complexity lives:

| Condition | Behavior |
|---|---|
| `VendorRateLimitError` | log, try next vendor |
| `VendorNotConfiguredError` | log, try next, remember as first error |
| `NoMarketDataError` | remember, try next; if no vendor has data → return `NO_DATA_AVAILABLE:` sentinel string instructing the agent not to fabricate |
| Any other exception | log loudly, try next; if nothing served the call → **raise** for core categories, or return a `DATA_UNAVAILABLE:` sentinel for optional ones (`macro_data`, `prediction_markets`) |

The design intent: enrichment data can degrade quietly, core price/fundamentals/news failures must
be loud, and a genuinely unavailable symbol must reach the LLM as an explicit "do not estimate"
instruction rather than an empty string it can hallucinate around.

### 6.3 Symbol normalization

[`symbol_utils.py`](../tradingagents/dataflows/symbol_utils.py) maps broker-style symbols to Yahoo
conventions via rules + an alias table: `XAUUSD → GC=F`, `EURUSD → EURUSD=X`, `BTCUSD → BTC-USD`,
`SPX500 → ^GSPC`. Applied at every yfinance entry point *and* in the realized-return lookup, so
identity, prices, and outcomes all reference the same instrument.

### 6.4 Caching

OHLCV is cached per symbol per day as CSV under `~/.tradingagents/cache/`. Empty/columnless cache
files count as misses (a failed fetch never poisons the cache), and a same-day cache that doesn't
yet reach the requested day is refetched within a freshness window. Ticker strings are passed
through `safe_ticker_component()` before being interpolated into any path — path-traversal
hardening applied to cache files, checkpoint DBs, and the results tree.

### 6.5 Sentiment is pre-fetched, not tool-called

The Sentiment Analyst is the exception to the ReAct pattern. It fetches Yahoo news + StockTwits
cashtag messages + Reddit posts **before** invoking the LLM and injects them as prompt blocks. The
reason is documented in the module: with only a news tool available but a prompt demanding social
analysis, models fabricated Reddit/X content under prompt pressure. All three fetchers degrade to
placeholder strings rather than raising.

---

## 7. LLM provider abstraction

[`llm_clients/`](../tradingagents/llm_clients/) has three layers:

1. **`factory.create_llm_client(provider, model, base_url, **kwargs)`** — lazy imports so merely
   importing the factory doesn't pull heavy SDKs or require keys. Native non-OpenAI APIs
   (Anthropic, Google, Azure, Bedrock) get dedicated clients; everything else goes to the registry.

2. **`OPENAI_COMPATIBLE_PROVIDERS`** — a declarative `ProviderSpec` table in `openai_client.py`.
   One row per provider (base URL, env override, key optionality, wire quirks via `chat_class`,
   Responses-API flag) replaces what used to be per-provider branching. Currently: openai, xai,
   deepseek, qwen/qwen-cn, glm/glm-cn, minimax/minimax-cn, openrouter, mistral, kimi, groq, nvidia,
   ollama, and a generic `openai_compatible` for vLLM/LM Studio/llama.cpp. Dual-region Chinese
   providers are separate rows because international and CN credentials aren't interchangeable.

3. **`capabilities.py`** — a per-model table of what the API actually accepts:
   `supports_tool_choice`, `supports_json_mode`, `supports_json_schema`,
   `preferred_structured_method`, plus quirk flags (DeepSeek's `reasoning_content` roundtrip,
   MiniMax's `reasoning_split`). `with_structured_output` consults it instead of hardcoding model
   name checks.

Two models are instantiated per run: `deep_think_llm` (Research Manager, Portfolio Manager) and
`quick_think_llm` (everything else, plus the reflector and signal processor). Cross-provider knobs
(`temperature`, `llm_max_retries`) are forwarded only when explicitly set, so each SDK keeps its own
default otherwise. `normalize_content()` flattens list-of-typed-blocks responses (Responses API,
Gemini 3) to plain strings.

---

## 8. Structured output

Four agents produce typed output: Research Manager (`ResearchPlan`), Trader (`TraderProposal`),
Portfolio Manager (`PortfolioDecision`), Sentiment Analyst (`SentimentReport`).

The pattern lives in [`structured.py`](../tradingagents/agents/utils/structured.py):

- `bind_structured()` at agent-creation time — returns `None` and logs a warning if the provider
  can't do structured output, so the agent permanently uses free text.
- `invoke_structured_or_freetext()` at call time — runs the structured call, renders the Pydantic
  instance back to markdown, and falls back to `llm.invoke()` on *any* failure (malformed JSON, a
  thinking model answering in prose instead of calling the tool, transient provider error).
- Every structured prompt appends `NO_EXTERNAL_TOOLS`, because schema-only binding exposes exactly
  one tool and a model reaching for search emits an unknown tool call that discards the whole
  structured attempt.

Rendering back to markdown is what keeps the rest of the system (display, reports, memory log)
consuming a single shape regardless of whether structured output succeeded.

The final rating is then extracted **deterministically** — `SignalProcessor` is a thin wrapper over
`parse_rating()`, a regex heuristic over the rendered `**Rating**: X` header. No second LLM call.
The 5-tier vocabulary (Buy / Overweight / Hold / Underweight / Sell) is centralized in
[`rating.py`](../tradingagents/agents/utils/rating.py).

---

## 9. Persistence

### 9.1 Decision log (append-only markdown)

[`TradingMemoryLog`](../tradingagents/agents/utils/memory.py) writes to
`~/.tradingagents/memory/trading_memory.md`. Two-phase:

- **Phase A (end of run):** append a `[date | ticker | rating | pending]` entry with the decision
  text. No LLM call. Idempotent via a raw-text scan.
- **Phase B (start of next same-ticker run):** for each pending entry, fetch the realized 5-day
  return and alpha vs a benchmark, ask the quick model for a 2–4 sentence reflection, and rewrite
  the entry atomically (temp file + `os.replace`).

Benchmark selection is suffix-driven: `.T → ^N225`, `.HK → ^HSI`, `.L → ^FTSE`, `.NS → ^NSEI`,
… with `SPY` as the no-suffix default and `benchmark_ticker` as a global override.

On the next run, `get_past_context()` injects the 5 most recent same-ticker entries plus 3
cross-ticker reflections — **into the Portfolio Manager's prompt only**.

### 9.2 Checkpoint resume

Opt-in (`checkpoint_enabled`). `propagate()` recompiles the workflow with a per-ticker
`SqliteSaver` at `~/.tradingagents/cache/checkpoints/<TICKER>.db`. The thread ID is a SHA-256 of
`TICKER:date:signature`, where the signature folds in analyst selection, debate rounds, risk rounds,
and asset type — so resuming under a *different graph shape* starts fresh instead of silently
continuing an incompatible run. Checkpoints are deleted on successful completion.

---

## 10. Configuration

One dict, [`default_config.py`](../tradingagents/default_config.py), with `TRADINGAGENTS_*` env
overrides driven by a single `_ENV_OVERRIDES` table. Coercion follows the *type of the existing
default*, and invalid values raise at startup rather than falling back — a misspelled boolean fails
loudly instead of quietly misconfiguring an unattended run.

Precedence on the CLI path is "explicit env/flag wins": if `TRADINGAGENTS_MAX_DEBATE_ROUNDS` is set,
the interactive research-depth selection does not override it; `--checkpoint/--no-checkpoint`
overrides the env var only when explicitly passed.

`dataflows/config.py` holds the module-global copy consulted by the data layer; `set_config()`
merges dict-valued keys one level deep so a partial `data_vendors` update keeps the other entries.

Key knobs: `llm_provider`, `deep_think_llm`, `quick_think_llm`, `backend_url`,
`max_debate_rounds`, `max_risk_discuss_rounds`, `temperature`, `llm_max_retries`,
`output_language`, `data_vendors` / `tool_vendors`, `news_article_limit`, `global_news_queries`,
`benchmark_ticker` / `benchmark_map`, `memory_log_max_entries`.

---

## 11. The two entry points — and how they differ

### Programmatic

```python
ta = TradingAgentsGraph(debug=True, config=DEFAULT_CONFIG.copy())
final_state, decision = ta.propagate("NVDA", "2026-01-15")
```

`propagate()` is the full path: resolve pending memory entries → optionally compile with a
checkpointer → build initial state with `past_context` + `instrument_context` → stream or invoke →
log state JSON → store the decision → clear the checkpoint → return `(state, rating)`.

### CLI

`tradingagents` / `python -m cli.main` → `cli/main.py:run_analysis()`. A Typer + Rich `Live`
dashboard: interactive selection (ticker, date, analysts, research depth, provider, models,
reasoning effort, language), then it builds the initial state itself and streams
`graph.graph.stream(...)` directly, updating per-agent status, a message/tool-call feed, token
stats, and per-analyst wall time. Reports are written incrementally under
`~/.tradingagents/logs/<TICKER>/<DATE>/reports/`, and it offers a final save + on-screen display.

> **Behavioral gap worth knowing:** the CLI **does not call `propagate()`** — it streams the graph
> object directly (`cli/main.py:1131`). Consequences on the CLI path:
> - The decision log is never written and `past_context` is never injected, despite the README
>   stating the decision log is "always on". Only the programmatic path exercises it.
> - `--checkpoint` sets `config["checkpoint_enabled"]`, but nothing consumes it: `self.graph` was
>   compiled in `__init__` **without** a checkpointer, and only `propagate()` recompiles with one.
>   `--clear-checkpoints` still works (it deletes files directly).
>
> The CLI does correctly call `graph.resolve_instrument_context()` itself, which is why identity
> grounding works on both paths. The memory/checkpoint wiring simply wasn't given the same
> treatment. If you rely on either feature, drive the graph via `propagate()`.

---

## 11b. The agent-callable layer (fork addition)

Not upstream. Added in this fork so an agent can run an analysis without a human at
the keyboard.

`tradingagents/runner.py` exposes `run_analysis(ticker, date, analysts, depth,
config_overrides)` — the CLI's selection logic with the prompting removed. It reuses
`normalize_ticker_symbol`, `detect_asset_type`, and `filter_analysts_for_asset_type`
from `cli/utils.py` so a headless run classifies symbols exactly as the interactive
one does, and it takes the canonical analyst order from the graph layer's own
`ANALYST_NODE_SPECS` rather than the CLI's separate copy.

It calls **`propagate()`**, not the CLI's streaming loop. That is deliberate: it means
the headless path gets the decision log, past-context injection, and checkpoint resume
that the CLI silently skips (§11).

The returned dict is intentionally small — ticker, date, rating, and report paths.
`final_state` is never returned; it holds every analyst report and would be tens of KB
of markdown flooding the caller's context. Callers read individual section files under
`report_dir` instead.

`scripts/analyze.py` is the command-line front end. Two guards live there because
there is no other layer to hold them:

- **A per-`(ticker, date)` lockfile** under `<data_cache_dir>/runs/`. A run is 15–25
  real LLM calls; an agent retrying a slow-looking command must not pay twice. Locks
  record the holder's PID, so one left by a killed process is reclaimed rather than
  wedging that ticker permanently.
- **Ordered failure reporting.** All input is validated before the API-key check, which
  in turn precedes the lock, so a typo'd analyst name is reported as a typo instead of
  surfacing as "set your API key". Distinct exit codes (2 bad input, 3 already running,
  4 no API key) let a caller tell a usage mistake from an environment problem.

stdout carries only the result, stderr carries progress, so `--json` output is always
parseable.

No MCP server. Claude Code and DeepSeek Harness can both run shell commands in the
background with no timeout ceiling, whereas an MCP tool call would be killed mid-run
(dsh's MCP client defaults to 60s). If a client that genuinely cannot shell out ever
needs this, an MCP wrapper would call `run_analysis()` unchanged.

---

## 12. Testing & CI

56 pytest files under `tests/`, marked `unit` / `integration` / `smoke`. Coverage skews toward the
brittle seams rather than the agent prose: provider registry and model validation, vendor routing
and error taxonomy, symbol normalization, look-ahead/date-boundary correctness, stale-OHLCV guards,
structured-output agents, checkpoint resume, CLI config precedence, i18n coverage, and
path-traversal hardening.

CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) runs three jobs: the suite on
Python 3.10–3.13, a clean-install smoke test that catches undeclared runtime deps by importing
`tradingagents` and `cli.main` from a bare `pip install .`, and `ruff check .` strict across the
whole repo (`E,W,F,I,B,UP,C4,SIM`, line length delegated to the formatter).

---

## 13. Cost and runtime model

Worth internalizing before running it:

- **LLM calls per run** ≈ (analysts × (1 + tool rounds)) + 2 debate turns + 1 research manager +
  1 trader + 3 risk turns + 1 PM ≈ **15–25 calls** at default depth, more with higher research
  depth or chatty tool loops.
- Analysts run **sequentially**; there is no parallelism anywhere in the graph.
- Deep-think model is used for exactly two nodes (Research Manager, Portfolio Manager). Everything
  else — including all debate turns, which are the bulk of the token spend — uses the quick model.
- Risk debators each re-read all four full analyst reports, so context grows quickly with round
  count.

---

## 14. Known sharp edges

1. **CLI bypasses `propagate()`** — memory log and checkpoint resume are inert on the CLI path
   (§11).
2. **Reproducibility is bounded.** The README is candid here: LLM sampling is non-deterministic,
   reasoning models ignore `temperature`, and news/StockTwits/Reddit return live content even for a
   pinned historical date. Only price/indicator windows are truly pinned. The identity and verified
   snapshot layers fix *fabrication*, not *variance*.
3. **Debate routers key off string prefixes** of speaker labels (`"Bull"`, `"Aggressive"`). Renaming
   a speaker label or translating it breaks routing — hence the defensive complete path maps.
4. **Whole-dict state replacement** in debate nodes: any new key added to `InvestDebateState` /
   `RiskDebateState` must be copied forward in every agent that touches it, or it silently vanishes.
5. **No execution layer.** `final_trade_decision` and the extracted rating are the end of the line.
   The "simulated exchange" in the README diagram does not exist in code.
6. **yfinance is a scraping-backed dependency** and the default vendor for five of six categories.
   Rate limits and schema drift are the most likely source of runtime breakage; the stale-data and
   empty-cache guards exist precisely because of it.

---

## 15. Quick reference — extending it

| Goal | Where to edit |
|---|---|
| Add an LLM provider | Row in `OPENAI_COMPATIBLE_PROVIDERS` + `PROVIDER_API_KEY_ENV` (+ `model_catalog.py` for CLI dropdown) |
| Add a model quirk | `llm_clients/capabilities.py` |
| Add a data vendor | Implement fetcher in `dataflows/`, register in `VENDOR_METHODS`, add to `VENDOR_LIST` |
| Add an agent tool | `@tool` wrapper in `agents/utils/*_tools.py` → `route_to_vendor` → bind in the analyst + its `ToolNode` in `trading_graph._create_tool_nodes` |
| Add an analyst | `ANALYST_NODE_SPECS` entry, factory in `graph/setup.py`, `should_continue_*` router, `AnalystType` enum, report key in `AgentState` and `reporting.py` |
| Expose a config key to env | One row in `_ENV_OVERRIDES` |
| Add a broker-symbol alias | `_ALIASES` in `symbol_utils.py` |
