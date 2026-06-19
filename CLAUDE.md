# CLAUDE.md — Quant Agent Project

> **AI assistant context file.** Read this first when working on this codebase.
> This file is the source of truth for project design, conventions, and goals.

---

## 1. PROJECT IDENTITY

**Name:** Quant Agent
**Goal:** A minimal, production-quality quant trading system that runs 24/7
**Capital:** Designed for $500 → $10,000 (retail scale)
**Timeline:** 7-day build → 90-day paper trade → live
**Markets:** Polymarket, Crypto (Binance), Stocks (Alpaca)

### What this project IS

- A single-process Python agent that scans markets, finds edge, sizes trades, executes
- A learning platform — every formula explained, every decision logged
- A real money system after 90 days of paper trading proves edge
- Battle-tested mathematics applied with discipline

### What this project is NOT

- **NOT** an HFT system (we don't compete on latency)
- **NOT** microservices / Kubernetes (single process is enough at this scale)
- **NOT** ML-heavy (statistical methods first, ML only when justified)
- **NOT** a black box (every decision must be explainable)
- **NOT** financial advice (this is engineering, not advice)

---

## 2. THE WEEK-LONG BUILD PLAN

```
┌─────────────────────────────────────────────────────────────┐
│  Day 1-2: DATA + BACKTESTER     (kills bad ideas fast)     │
│  Day 3:   RISK ENGINE           (keeps you alive)           │
│  Day 4:   SIGNAL GENERATION     (finds the edge)            │
│  Day 5:   PAPER TRADING LOOP    (validates everything)      │
│  Day 6:   DASHBOARD + ALERTS    (so you know what's up)     │
│  Day 7:   PRODUCTIONIZE         (logging, configs, deploy)  │
└─────────────────────────────────────────────────────────────┘

After Day 7:
  → 90 days paper trading (NO REAL MONEY)
  → If win rate > 60%, Sharpe > 1.5, max DD < 10% → graduate
  → Start with $100 live capital, scale only on profit
```

### Day-by-Day Acceptance Criteria

```
Day 1-2 DONE when:
  ✓ Can fetch historical data from Binance (1y of 1d klines)
  ✓ Can run a momentum strategy backtest in < 5 seconds
  ✓ Backtest includes realistic costs (commission + spread + slippage)
  ✓ Walk-forward validation works (no look-ahead bias)

Day 3 DONE when:
  ✓ Risk engine rejects trades with insufficient edge
  ✓ Kelly criterion sizes positions correctly
  ✓ Daily loss limit (2%) auto-halts trading
  ✓ Max drawdown limit (8%) pauses all strategies

Day 4 DONE when:
  ✓ 3 strategies working: arb, mean reversion, momentum
  ✓ Each strategy outputs a signal in [-1, +1] range
  ✓ Signals are combined by IC-weighted average
  ✓ Hurst exponent gates strategy selection

Day 5 DONE when:
  ✓ Paper trader executes simulated trades with full costs
  ✓ State persists across restarts (SQLite)
  ✓ Stop-losses fire correctly
  ✓ Take-profits fire correctly

Day 6 DONE when:
  ✓ Terminal dashboard shows live P&L, positions, signals
  ✓ Daily summary email/notification works
  ✓ Telegram/Discord alerts on circuit breakers

Day 7 DONE when:
  ✓ Config in environment variables (12-factor)
  ✓ Runs as systemd/launchd service
  ✓ Structured JSON logs
  ✓ Health endpoint for monitoring
```

---

## 3. ARCHITECTURE (Minimal but Sound)

```
                        config.py
                             │
                             ▼
                      ┌──────────────┐
                      │   main.py    │  ← single entry point
                      │  (orchestr.) │
                      └──────┬───────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
   ┌─────────┐         ┌──────────┐        ┌──────────┐
   │ scanners│         │  engine  │        │   paper  │
   │ (data)  │         │  (risk + │        │  trading │
   │         │         │   math)  │        │          │
   └────┬────┘         └────┬─────┘        └────┬─────┘
        │                   │                   │
        └───────────────────┼───────────────────┘
                            ▼
                    ┌──────────────┐
                    │  SQLite DB   │  ← state lives here
                    │  + JSON logs │
                    └──────────────┘
                            │
                            ▼
                    ┌──────────────┐
                    │  dashboard   │
                    └──────────────┘
```

### Why this architecture

- **Single process** → easy to debug, deploy, reason about
- **SQLite** → zero ops, transactional, sufficient at this scale (millions of rows)
- **JSON logs** → grep-able, parseable, future-proof
- **No services** → no networking failures to debug at 3am

### When to upgrade (NOT before)

```
Single process is fine until ONE of these is true:
  → Capital > $100,000 (multi-strategy diversification matters)
  → > 100 trades/day (need queue + async)
  → > 5 strategies (need service isolation)
  → Latency-sensitive strategies (need C++/Rust execution)

Don't over-engineer. Premature optimisation kills more startups than scaling problems.
```

---

## 4. FILE STRUCTURE

```
quant-agent/
├── CLAUDE.md                  ← YOU ARE HERE (context for AI assistants)
├── README.md                  ← Human-facing quick start
├── config.py                  ← ALL configuration in one place
├── main.py                    ← Entry point — `python main.py`
├── requirements.txt           ← Pinned dependencies
├── .env.example               ← Environment variable template
│
├── core/                      ← Math library — pure functions
│   ├── __init__.py
│   └── math_engine.py         ← Kelly, Bayes, Z-score, GARCH, VaR, etc.
│
├── scanners/                  ← Market data fetchers
│   ├── polymarket.py          ← Polymarket scanner + arb detection
│   └── crypto.py              ← Binance scanner + signal generation
│
├── engine/                    ← Decision-making
│   └── risk.py                ← 7-layer risk gates, position sizing, stops
│
├── paper_trading/             ← Simulation layer
│   └── simulator.py           ← Realistic paper execution with costs
│
├── dashboard/                 ← Visualization
│   └── tracker.py             ← Terminal dashboard with colors
│
├── data/                      ← (Created at runtime)
│   ├── trades.db              ← SQLite: trades, positions, P&L
│   ├── prices.db              ← SQLite: historical OHLCV
│   └── logs/                  ← JSON logs (rotated daily)
│
└── tests/                     ← Tests for every formula
    ├── test_math.py
    ├── test_risk.py
    └── test_scanners.py
```

---

## 5. CODING CONVENTIONS

### File rules

```python
# Every Python file starts with:
"""
MODULE NAME — one-line purpose
================================
2-3 sentence description of what this does and when to use it.
"""
```

### Function rules

```python
def function_name(param: type) -> ReturnType:
    """
    One-line description.

    Args:
        param: What this parameter means

    Returns:
        What is returned and its shape

    Example:
        >>> function_name(0.5)
        0.25
    """
    # Implementation
```

### Naming

```
Variables:      snake_case
Functions:      snake_case
Classes:        PascalCase
Constants:      UPPER_SNAKE_CASE
Private:        _leading_underscore
Type aliases:   PascalCase

Boolean prefix: is_ / has_ / can_ / should_
Counters:       n_trades, n_wins, count_violations
```

### Error handling

```python
# DO this — graceful degradation with logging
try:
    price = fetch_price(symbol)
except RequestException as e:
    logger.warning(f"Price fetch failed for {symbol}: {e}")
    price = None  # Caller checks

# DON'T do this — silent swallowing
try:
    price = fetch_price(symbol)
except:  # NEVER use bare except
    pass

# DON'T do this — uncaught exceptions kill the process
price = fetch_price(symbol)  # crashes on network blip
```

### Logging (every decision must be loggable)

```python
import logging
logger = logging.getLogger(__name__)

# Trade decisions ALWAYS get logged
logger.info("Trade decision", extra={
    "symbol": "BTCUSDT",
    "decision": "REJECT",
    "reason": "edge_too_thin",
    "edge": 0.012,
    "min_required": 0.030,
})

# Risk events get logged at WARNING
logger.warning("Risk limit approached", extra={
    "limit_type": "daily_loss",
    "current": -0.018,
    "limit": -0.020,
})

# Circuit breakers get logged at CRITICAL
logger.critical("Circuit breaker triggered: max drawdown")
```

---

## 6. THE 10 NON-NEGOTIABLE RULES

These are HARD CONSTRAINTS. Never violate them, no matter what.

```
1. PAPER TRADING FIRST
   → Set PAPER_TRADING = True until 90 days of profitable results
   → Real money switch requires explicit human action

2. MAX 0.5% RISK PER TRADE
   → Per-trade max loss = capital × 0.005
   → Stop loss is mandatory and pre-funded

3. MAX 2% DAILY LOSS
   → Hits this → halt ALL trading for 24h
   → No "I'll just try one more"

4. MAX 8% DRAWDOWN
   → Hits this → pause all strategies for review
   → Re-enable only after investigation

5. QUARTER-KELLY ONLY
   → Never bet full Kelly (too volatile)
   → KELLY_FRACTION = 0.25 is the maximum

6. MIN 3% EDGE
   → Below this, costs eat the edge
   → If edge < 3%, skip the trade

7. NEVER ADD TO LOSERS
   → If a trade is losing, the model said WRONG
   → Don't average down — exit at stop

8. ALWAYS LOG, NEVER HIDE
   → Every decision: logged with context
   → Every error: logged with stack trace

9. NO TRADING WITHOUT TESTS
   → New strategy → write tests first
   → Failing test = no deploy

10. NO BLACK BOX
    → Must be able to explain WHY every trade was placed
    → Strategy without explanation = strategy that fails silently
```

---

## 7. KEY COMMANDS

### Daily Operations

```bash
# Start the agent (24/7)
python main.py

# Single scan (no loop) — good for testing
python main.py --scan

# Show performance report
python main.py --report

# Demo all math formulas
python main.py --math

# Run full paper trading test session
python run_paper_trading.py

# Visual dashboard with simulated 30 days
python test_dashboard.py
```

### Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run all tests
pytest tests/ -v

# Check code style
ruff check .
black --check .

# Backtest a specific strategy
python -m tools.backtest --strategy mean_reversion --start 2023-01-01 --end 2024-12-31
```

### Debugging

```bash
# Tail live logs
tail -f data/logs/agent.log | jq

# Inspect trade database
sqlite3 data/trades.db "SELECT * FROM trades ORDER BY open_time DESC LIMIT 10"

# Check risk state
cat risk_state.json | jq
```

---

## 8. CORE MATHEMATICAL FORMULAS

All implemented in `core/math_engine.py`. Each is a pure function.

```
┌─────────────────────────────────────────────────────────────┐
│ FORMULA                  USE CASE                  FILE      │
├─────────────────────────────────────────────────────────────┤
│ Kelly Criterion          Position sizing           math_eng  │
│ Bayesian Update          Probability revision      math_eng  │
│ Z-Score                  Mean reversion signal     math_eng  │
│ Hurst Exponent           Regime detection          math_eng  │
│ GARCH(1,1)               Volatility forecast       math_eng  │
│ Value at Risk            Risk measurement          math_eng  │
│ Sharpe / Sortino         Performance metric        math_eng  │
│ Cointegration (ADF)      Pairs trading validity    math_eng  │
│ Expected Value           Trade filter              math_eng  │
│ Momentum Signal          Trend following           math_eng  │
└─────────────────────────────────────────────────────────────┘
```

### When to use what

```
Hurst < 0.45  →  Mean reversion strategies (Z-score, pairs)
Hurst > 0.55  →  Momentum strategies (TSMOM)
Hurst ~ 0.50  →  Arbitrage only (no directional edge)

|Z-score| > 2.0 + mean-reverting regime → entry signal
|Z-score| < 0.3                          → exit signal
|Z-score| > 3.5                          → stop loss

Always size with Kelly (quarter), always adjust by GARCH vol
```

---

## 9. THE BACKTEST CHECKLIST

Before any strategy reaches paper trading:

```
☐ Walk-forward validated (not just in-sample)
☐ Includes commission costs (0.1% per side)
☐ Includes spread costs (varies by asset)
☐ Includes slippage (0.05%+ depending on size)
☐ Includes market impact (λ × √(size/ADV))
☐ Uses point-in-time data (no look-ahead bias)
☐ Tested across multiple market regimes
☐ Sharpe > 1.5 out-of-sample
☐ Max drawdown < 15% out-of-sample
☐ Beats buy-and-hold on risk-adjusted basis
☐ Survives Bonferroni correction (multiple testing)
☐ Has economic intuition (you can explain WHY it works)
```

If ANY checkbox is unchecked → strategy stays in research, not paper trading.

---

## 10. EVOLUTION ROADMAP

```
NOW (Week 1):
  ✓ Single process Python agent
  ✓ SQLite state
  ✓ Terminal dashboard
  ✓ Polymarket + Binance scanning
  ✓ 3 strategies running

NEXT (Month 1-3):
  → Add Alpaca for stock trading
  → Add 2 more strategies (volatility carry, factor)
  → Build proper walk-forward backtester
  → 90 days of paper trading data
  → Add Telegram alerts

THEN (Month 3-6):
  → Migrate to PostgreSQL (more concurrent writes)
  → Add Redis for hot cache
  → Containerize with Docker
  → Add Grafana dashboards
  → Start with $100 live capital

LATER (Month 6-12):
  → Multi-region deploy (HA)
  → Split into services (data / signal / execution)
  → Add ML signals (gradient boosting on alt data)
  → Scale to $5,000+ live capital

LONG TERM (Year 2+):
  → Kubernetes deploy
  → Multiple uncorrelated strategies (20+)
  → Institutional-grade infrastructure
  → Scale based on actual track record
```

**Rule:** Never advance to the next stage without completing the current one.

---

## 11. WHAT TO TELL CLAUDE WHEN ASKING FOR HELP

When asking Claude (or any AI) to modify this codebase, include:

```
1. Which file you're working in
2. What the function should do
3. What the constraints are (from this CLAUDE.md)
4. Whether it changes risk behaviour (if yes → triple-check)
5. The test that verifies it works
```

### Example good prompt

> "I want to add a new signal for funding rate arbitrage in
> `scanners/crypto.py`. It should:
> - Find pairs with funding rate > 30% annualized
> - Only return signals where edge > 3% (per CLAUDE.md rule 6)
> - Be logged like other signals
> - Have a corresponding test in `tests/test_scanners.py`"

### Example bad prompt

> "Make the trader better"  ← Too vague, no constraints

---

## 12. DEFINITIONS OF "DONE"

```
A FEATURE is done when:
  ✓ Code is written and committed
  ✓ Has unit tests (>90% coverage)
  ✓ Logs important decisions
  ✓ Updated in CLAUDE.md if behaviour changes
  ✓ Passes the backtest checklist (if a strategy)
  ✓ Risk implications documented

A STRATEGY is done when:
  ✓ All of "feature done" criteria
  ✓ Walk-forward validated 5+ years
  ✓ 90 days of paper trading completed
  ✓ Sharpe > 1.5, MaxDD < 10%, WinRate > 60%
  ✓ Can be explained in plain English

A SYSTEM is "production-ready" when:
  ✓ Runs 24/7 without crashing for 7 days
  ✓ Auto-recovers from network failures
  ✓ All circuit breakers tested
  ✓ Disaster recovery documented and rehearsed
  ✓ Multi-source data with cross-validation
```

---

## 13. CRITICAL FILES — DO NOT BREAK

These files require extra care when modifying:

```
config.py           → Wrong values here = real money loss
engine/risk.py      → The capital preservation layer
core/math_engine.py → All other code depends on this

When modifying any of these:
  1. Write tests FIRST
  2. Run full test suite
  3. Backtest before deploying
  4. Document the change in this CLAUDE.md
```

---

## 14. ANTI-PATTERNS (what to NEVER do)

```
❌ "Just this one time, let me increase the position size"
   → The rules exist for a reason. Override = ego.

❌ "The backtest looks perfect"
   → Backtests always look perfect. Be skeptical.

❌ "I'll add the stop loss later"
   → Stop loss BEFORE entry, or no entry.

❌ "This signal worked in last month's data, deploy it"
   → 1 month is noise. Need 5+ years walk-forward.

❌ "Let me re-fit the parameters to the recent data"
   → That's overfitting. Walk-forward exists for a reason.

❌ "The risk engine is too restrictive, let me loosen it"
   → If the risk engine rejects trades, the trades were bad.

❌ "Trust me, this strategy is special"
   → Markets don't care about feelings. Show me the numbers.

❌ "I'll just trade real money to test it faster"
   → Real money makes you emotional. Paper trade first.
```

---

## 15. CONTACT / SUPPORT

```
PROJECT OWNER: Monis Malik
LOCATION:      /Users/monismalik/Desktop/quant-agent/
STATUS:        Active development — paper trading phase
GIT:           [add when initialized]
```

---

## QUICK REFERENCE CARD

```
┌──────────────────────────────────────────────────────────┐
│  Start agent:           python main.py                   │
│  Run tests:             pytest tests/                    │
│  View dashboard:        python test_dashboard.py         │
│  Performance report:    python main.py --report          │
│  Math formulas demo:    python main.py --math            │
│                                                          │
│  Config file:           config.py                        │
│  Risk rules:            See Section 6 above              │
│  State files:           data/*.db, risk_state.json       │
│  Logs:                  data/logs/agent.log              │
│                                                          │
│  RISK LIMITS (hard):                                     │
│    Per-trade loss:      0.5% of capital                  │
│    Daily loss:          2.0% (auto-halt)                 │
│    Max drawdown:        8.0% (pause strategies)          │
│    Min edge:            3.0% net after costs             │
│    Kelly fraction:      0.25 (quarter Kelly)             │
│                                                          │
│  GRADUATION CRITERIA (paper → live):                     │
│    Days:                90+                              │
│    Win rate:            > 60%                            │
│    Sharpe:              > 1.5                            │
│    Max DD:              < 10%                            │
│    Min trades:          20+                              │
└──────────────────────────────────────────────────────────┘
```

**Last updated:** 2026-05-20
**Maintained by:** Claude (AI) + Monis Malik (human-in-the-loop)
