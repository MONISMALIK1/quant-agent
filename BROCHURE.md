<!--
  QUANT AGENT — PROJECT BROCHURE
  A one-document overview of the system, its architecture, and honest status.
-->

<div align="center">

# ⚡ QUANT AGENT
### An Adaptive, Self-Supervising Crypto Trading System

*A momentum strategy wrapped in institutional-grade risk control,
online learning, and an autonomous market-watch layer —
built to tell the truth about itself.*

`Paper-trading only` · `Real Binance market data` · `81 tests passing` · `Honest by design`

</div>

---

## 🎯 What It Is

Quant Agent is an end-to-end systematic trading system that scans live crypto
markets, detects statistical dislocations, and routes only the high-conviction,
strategy-aligned ones through a layered risk-and-learning pipeline — entirely on
paper, with hard gates that must be cleared before real capital is ever considered.

It is built on one principle most trading bots ignore:

> **Honest measurement first. A system that can't tell a real edge from a lucky
> backtest is worse than no system at all.**

---

## 🧠 The Strategy — Adaptive Long/Short Momentum

A trend-following momentum strategy across 6 major crypto pairs (BTC, ETH, SOL,
BNB, AVAX, LINK) on daily bars.

| Rule | Logic |
|------|-------|
| **Long entry** | 30-day return > +5% **and** price > MA50 > MA20 |
| **Short entry** | 30-day return < −10% **and** price < MA50 < MA20 (alts only) |
| **Exit** | MA30 trend-break, 10% hard stop, or 60-day timeout |
| **Edge profile** | Wins ~33% of trades, but winners pay ~2.8× the losers |

The edge is asymmetric: it cuts losers fast and lets winners run for weeks.

### Backtest — 2 years of real Binance data

| Metric | Result |
|--------|--------|
| Total return | **+23.8%** ($500 → $618.93) |
| Max drawdown | **10.5%** *(equity-curve, institutional method)* |
| Sortino ratio | **3.98** |
| Profit factor | **1.37** |
| Sharpe ratio | 0.97 |
| Trades | 134 (both long & short books profitable) |

---

## 🏗️ The Architecture — 9 Layers of Defense

The signal is simple; the system around it is not. Every trade must survive
nine independent layers before it touches the book.

```
   LIVE MARKET DATA  (real Binance feed)
            │
   ┌────────▼─────────┐
   │ 1. SIGNAL ENGINE │  momentum + MA-trend filter
   ├──────────────────┤
   │ 2. KELLY SIZING  │  quarter-Kelly position sizing
   │ 3. GARCH VOL     │  volatility-scaled exposure
   │ 4. HURST / Z     │  regime & dislocation checks
   ├──────────────────┤
   │ 5. ML GATE       │  gradient-boosted quality filter (advisory)
   │ 6. BANDIT LEARN  │  Bayesian online learning per market/arm
   ├──────────────────┤
   │ 7. RISK ENGINE   │  per-trade / daily / drawdown circuit breakers
   │ 8. ANOMALY WATCH │  5-detector market surveillance agent
   │ 9. SUPERVISOR    │  autonomous health + cadence + go-live gating
   └────────┬─────────┘
            ▼
     PAPER EXECUTION  →  walk-forward exit on REAL forward prices
```

### Layer Highlights

**🤖 The Learning Engine** — A contextual bandit with Bayesian (Beta/Thompson)
posteriors that learns *which markets and directions* to trust. It updates after
every closed trade, tracks calibration (Brier score), and vetoes losing arms
while sizing up winners — all on the strategy's true low-win-rate / high-reward
profile.

**👁️ The Anomaly Watcher** — An autonomous agent that scans live markets across
**5 statistical detectors** (price dislocation, return outlier, volume spike,
volatility-regime shift, momentum extreme). It flags only *corroborated*
dislocations that align with the strategy — separating tradeable opportunities
from mere noise — and routes them through the same gates, never around them.

**🛡️ The Supervisor** — A watchdog agent that runs every cycle: checks data
freshness, database integrity, learning state, and a *self-healing* circuit
breaker; enforces one real session per calendar day (no "evidence inflation");
and measures the go-live gates that stand between paper and real money.

---

## 🚦 Go-Live Discipline

Real capital is gated behind **four hard, non-negotiable checks**. The system
will not declare itself ready until all four pass:

| Gate | Requirement | Status |
|------|-------------|--------|
| Backtest max drawdown | ≤ 25% | ✅ **10.5%** |
| Real forward calendar days | ≥ 90 | ⏳ accumulating |
| Real strategy trades executed | ≥ 30 | ⏳ accumulating |
| Statistical significance (t-stat) | ≥ 2.0 | ⏳ 1.35 |

This is the feature, not a limitation. Most systems blow up because they skip
exactly this discipline.

---

## ✅ Engineering Integrity

- **81 automated tests passing** across the math engine and learning layers
- **Walk-forward exits on real forward prices** — no simulated or assumed fills
- **Self-healing risk state** — circuit breakers trip on breach, re-arm on recovery
- **Full audit trail** — every session, trade, signal, and anomaly persisted to SQLite
- **No API keys, no live order routing** — paper-only by construction

---

## 📊 Honest Status

We believe a brochure should tell the truth, so here it is plainly:

> **What's proven:** the *engineering* — honest exits, correct risk math, a
> working learning loop, live market surveillance, and disciplined gating.
>
> **What's not yet proven:** the *edge*. The strategy is modestly profitable in
> backtest but not yet statistically significant (t-stat 1.35), and forward
> validation is still in progress. **This system is not ready for real money,
> and it says so itself.**

That honesty is the point. The infrastructure is built to host a *better* signal
the moment one is found — and to never again confuse a lucky backtest for a
real edge.

---

<div align="center">

### Quant Agent
*Built to learn. Designed to wait. Honest by default.*

`python3 core/supervisor.py` — system status & go-live gates
`python3 core/anomaly_watcher.py` — live market surveillance
`python3 run_paper_trading.py` — run a paper session

</div>
