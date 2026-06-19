# Minimal System Design — 1 Week Build

A trading system that's small enough to build in 7 days, but solid enough to actually make money.

---

## The Philosophy

```
Don't build the spaceship.
Build the working bicycle that goes uphill.

Then upgrade pieces only when proven necessary.
```

**Maximum complexity for week 1:**
- 1 process
- 1 database (SQLite)
- 1 deployment (your machine)
- 3 strategies
- 0 microservices

---

## The 7-Day Build Schedule

### DAY 1 — Foundation & Data
```
Morning:
  → Set up project structure (DONE)
  → Install dependencies: numpy, scipy, requests, pandas
  → Create config.py with all settings (DONE)

Afternoon:
  → Build market data fetcher (Binance + Polymarket APIs)
  → Save historical data to SQLite (1 year of daily bars)
  → Write 5 unit tests for data fetchers

Evening:
  → Verify data integrity: no gaps, no duplicates
  → Compare prices against second source (CoinGecko)

Goal: Reliable data flowing in.
```

### DAY 2 — Backtester
```
Morning:
  → Build event-driven backtester (single file: backtester.py)
  → Support: market orders, limit orders, stops
  → Include: commission (0.1%), spread (0.1%), slippage (0.05%)

Afternoon:
  → Implement walk-forward validation
  → 60/40 split, sliding window
  → Output: Sharpe, MaxDD, Win Rate, Profit Factor

Evening:
  → Backtest buy-and-hold as baseline
  → Backtest a random strategy (must lose money — sanity check)

Goal: Can answer "would this strategy have worked?"
```

### DAY 3 — Risk Engine
```
Morning:
  → Position sizing module (Kelly + vol adjustment)
  → Per-trade loss limit (0.5% of capital)
  → Stop-loss calculator (2× ATR)

Afternoon:
  → Daily loss limit (2% kill switch)
  → Max drawdown limit (8% halt)
  → Correlation check (no over-concentration)

Evening:
  → Circuit breaker integration
  → State persistence to SQLite
  → Test: simulate 5 losing trades, verify halt fires

Goal: System cannot lose more than the limits.
```

### DAY 4 — Signal Generation
```
Morning:
  → Strategy 1: Polymarket sum arbitrage
  → Strategy 2: Crypto mean reversion (Z-score)

Afternoon:
  → Strategy 3: Crypto momentum (TSMOM)
  → Hurst exponent gate (only trade in matching regime)

Evening:
  → Signal combiner (IC-weighted average)
  → Each signal output in [-1, +1] range
  → Backtest each strategy individually

Goal: 3 working strategies with positive backtested edge.
```

### DAY 5 — Paper Trading Engine
```
Morning:
  → Build PaperTrader (executes against live market data)
  → Simulate realistic fills with all costs
  → State persists across restarts

Afternoon:
  → Order lifecycle: signal → risk check → execute → monitor
  → Stop-loss monitoring (check every 60s)
  → Take-profit monitoring

Evening:
  → Position management
  → P&L calculation (realized + unrealized)
  → End-of-day summary

Goal: System trades on paper exactly like it would with real money.
```

### DAY 6 — Dashboard & Monitoring
```
Morning:
  → Terminal dashboard (curses or rich library)
  → Real-time: capital, P&L, open positions, signals

Afternoon:
  → Daily summary report (Markdown/HTML)
  → Log aggregation: structured JSON
  → Health check endpoint (HTTP)

Evening:
  → Telegram/Discord webhook alerts
  → Critical events: circuit breaker, large loss, system halt
  → Daily morning report: "Last 24h, here's what happened"

Goal: Can monitor agent from your phone.
```

### DAY 7 — Productionize
```
Morning:
  → Move secrets to .env file
  → Environment-based config (dev/paper/live)
  → Pin all dependencies in requirements.txt

Afternoon:
  → Logging: structured JSON, rotated daily
  → Error recovery: auto-restart on crash
  → systemd service (Linux) or launchd (Mac)

Evening:
  → Full system test: kill the process, verify recovery
  → Network failure test: pull WiFi, verify graceful degradation
  → 24-hour soak test starts

Goal: Can run unattended for 90 days.
```

---

## The Architecture Diagram

```
                    ┌─────────────────────┐
                    │     YOUR MACHINE    │
                    │  (or $5/mo VPS)     │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │     main.py         │  ← single Python process
                    │   (asyncio loop)    │
                    └──────────┬──────────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        │                      │                      │
        ▼                      ▼                      ▼
   ┌─────────┐           ┌──────────┐         ┌─────────────┐
   │ Scanner │           │   Risk   │         │ PaperTrader │
   │ (data)  │◄─────────►│  Engine  │◄───────►│ (execution) │
   └────┬────┘           └────┬─────┘         └──────┬──────┘
        │                     │                      │
        │                     ▼                      │
        │              ┌────────────┐                │
        │              │  SQLite    │                │
        │              │  (state)   │                │
        │              └────────────┘                │
        │                                            │
        └───────────► JSON Logs ◄────────────────────┘
                     (data/logs/)
                          │
                          ▼
                 ┌─────────────────┐
                 │   Dashboard     │
                 │  (terminal +    │
                 │   Telegram)     │
                 └─────────────────┘
```

---

## What You Get After 7 Days

```
✓ Working trading agent (paper mode)
✓ 3 backtested strategies
✓ Real risk management
✓ Live dashboard
✓ Phone alerts
✓ 24/7 operation
✓ Full audit trail

What you DON'T have yet:
✗ Live capital deployment (intentional — 90 days paper first)
✗ ML signals (not needed yet)
✗ Microservices (not needed at this scale)
✗ Multi-region failover (not needed for paper)
```

---

## Tech Stack (Minimal & Boring)

```
┌─────────────────────────────────────────────────┐
│ COMPONENT          │ TECH              │ WHY    │
├─────────────────────────────────────────────────┤
│ Language           │ Python 3.12       │ Fast to ship, libraries
│ Math               │ NumPy + SciPy     │ Standard
│ HTTP               │ requests          │ Simple, reliable
│ Database           │ SQLite            │ Zero ops, transactional
│ Logging            │ structlog → JSON  │ Grep-able
│ Process management │ systemd / launchd │ Auto-restart
│ Alerts             │ Telegram bot      │ Free, on phone
│ Dashboard          │ rich (terminal)   │ Beautiful, no web
│ Tests              │ pytest            │ Standard
│ Linting            │ ruff + black      │ Fast, consistent
└─────────────────────────────────────────────────┘
```

**Notably NOT in stack:**
- Docker (overkill for week 1)
- Kubernetes (overkill until $100k+)
- Kafka (overkill until 10k+ msgs/sec)
- PostgreSQL (SQLite is fine until concurrent writes)
- Microservices (single process is easier to debug)
- React dashboard (terminal is faster, simpler)
- ML frameworks (statistical methods first)

---

## The Money Flow

```
You start with:         $500 (paper money)
                              │
                              ▼
           ┌──────────────────────────────────┐
           │  Polymarket Arb        40% = $200 │
           │  Crypto Strategies     40% = $200 │
           │  Stock Strategies      10% = $50  │
           │  Cash Reserve          10% = $50  │
           └──────────────────────────────────┘
                              │
                              ▼
        Per-trade max risk:   0.5% = $2.50
        Daily max loss:       2.0% = $10
        Max drawdown:         8.0% = $40
                              │
                              ▼
        After 90 days paper trading:
          If Sharpe > 1.5, WinRate > 60% → graduate
          Start with $100 LIVE
          Scale 2x every profitable month
          $100 → $200 → $400 → $800 → $1600...
                              │
                              ▼
        Target: $5,000-10,000 in live capital by Year 1
        With 15-25% annual returns
        = $750-2,500 actual profit Year 1
```

---

## Risk Hierarchy (in execution order)

Every trade signal flows through this gauntlet:

```
1. SIGNAL VALIDATION
   ✓ Is the signal in [-1, +1]?
   ✓ Has the underlying data updated recently?
   ✓ Is the strategy enabled?

2. EDGE CHECK
   ✓ Is net edge > 3% after costs?
   ✓ Is win probability > 60%?
   ✓ Is EV positive after transaction costs?

3. POSITION SIZING
   ✓ Quarter-Kelly calculation
   ✓ Adjust by GARCH volatility
   ✓ Cap at 10% of capital per trade

4. PORTFOLIO CHECKS
   ✓ Not already at max correlation
   ✓ Not over factor exposure limits
   ✓ Within strategy capital allocation

5. RISK STATE
   ✓ Daily loss budget remaining
   ✓ Drawdown not at threshold
   ✓ Circuit breakers not tripped

6. EXECUTION CHECKS
   ✓ Sufficient liquidity (book depth)
   ✓ Spread not abnormally wide
   ✓ Volatility not extreme

7. FINAL APPROVAL
   ✓ Pre-trade snapshot taken
   ✓ Stop-loss order ready
   ✓ Audit log written

→ EXECUTE
```

If ANY check fails, the trade is rejected and logged.

---

## The 1-Page Mental Model

```
                     ┌──────────────────┐
                     │   THE 5 Q's      │
                     │  (every cycle)   │
                     └──────────────────┘

   ┌─────────────────────────────────────────────────┐
   │                                                 │
   │  Q1: What's the regime? (Hurst, vol, news)     │
   │       → Trending? Mean-reverting? Chaotic?     │
   │                                                 │
   │  Q2: Is there edge here? (signal, model)       │
   │       → Compute expected value                  │
   │                                                 │
   │  Q3: How much should I bet? (Kelly, vol adj)   │
   │       → Quarter Kelly, scaled by GARCH         │
   │                                                 │
   │  Q4: What's my exit? (stop, target, time)      │
   │       → Set BEFORE entry, never after          │
   │                                                 │
   │  Q5: Can I survive being wrong? (risk)         │
   │       → Yes? Trade. No? Skip.                  │
   │                                                 │
   └─────────────────────────────────────────────────┘
```

---

## When to Upgrade (Triggers)

```
UPGRADE TRIGGER                      →  WHAT TO ADD
──────────────────────────────────────────────────────────

5+ strategies running                →  Service split (data/signal/exec)
$10k+ live capital                   →  Real-time monitoring + alerts
100+ trades/day                      →  Async execution + queue
Need <1s latency                     →  Move to compiled language for hot path
Multiple time zones                  →  Cloud deploy + 24/7 monitoring
External users / regulatory          →  Audit trail + compliance reports
Team of 2+                           →  Git + CI/CD + code review

DO NOT UPGRADE BEFORE THESE TRIGGERS.
Premature complexity = guaranteed bugs + slower iteration.
```

---

## Success Metrics (Week 1)

```
By end of Day 7, you should have:

✓ Agent runs for 24 hours without crashing
✓ At least 5 simulated trades executed
✓ All 7 risk gates demonstrably working
✓ Dashboard updates in real-time
✓ Phone alerts firing correctly
✓ Backtest matches paper trading within 5%
✓ Full test suite passing
✓ Can explain every line of code

If you have these → You're ahead of 95% of retail algo traders.
```

---

## The Daily Routine (Once Running)

```
EVERY MORNING (5 min):
  → Check overnight P&L
  → Review any circuit breaker events
  → Approve/reject high-risk opportunities

EVERY EVENING (10 min):
  → Review day's trades
  → Update market journal
  → Check signal IC decay

EVERY WEEK (30 min):
  → Full performance review
  → Walk-forward validate strategies
  → Adjust risk limits if warranted

EVERY MONTH (2 hours):
  → Comprehensive backtest of all strategies
  → Check factor exposures
  → Plan next month's improvements
```

---

## What This Design Optimizes For

```
✓ TIME TO MARKET   — 7 days vs 6 months
✓ DEBUGGABILITY    — single process, single language
✓ COST             — runs on a $5/mo VPS or your laptop
✓ SAFETY           — overkill on risk management
✓ LEARNING         — every formula explained, every decision logged

✗ NOT OPTIMIZED FOR:
  - Sub-millisecond latency
  - Massive scale (>$1M capital)
  - Team of 10 engineers
  - High-frequency trading
  - Cryptocurrency mining
```

---

## The Honest Conclusion

This system, built in 7 days, can realistically:

```
Year 1 (paper + small live):  Learn the trade, build track record
Year 2 ($1k-5k live):          5-15% annual returns
Year 3 ($5k-25k live):         10-25% annual returns
Year 4+ ($25k+ live):          Decide: stay solo or hire/raise capital
```

**It will not make you rich quickly.**
**It will give you the foundation to build wealth slowly and systematically.**

That's the deal.
