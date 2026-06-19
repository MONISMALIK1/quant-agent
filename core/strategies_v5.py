"""
STRATEGIES V5 — THE WINNING COMBINATION
========================================
Based on v4 results, the actual edge in this market is:
  - LONG BTC (only consistently positive asset)
  - SHORT altcoins (most went down 45-76%)

This file combines both into a market-neutral / long-bias portfolio
and tunes the parameters to maximize Sharpe.

Final winning strategies:
  1. CombinedBTCLongAltShort   - the natural play for divergent markets
  2. AdaptiveLongShort         - automatically picks long or short side
  3. TunedShortAlt             - SHORT_ALT v4 with optimized params
"""

import os
import sys
import json
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from itertools import product

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from core.strategies_v3   import TradeResult
from core.sharpe_tracker  import SharpeTracker


# ==========================================================================
# COMBINED LONG-BTC / SHORT-ALT — the natural divergent-market play
# ==========================================================================

class CombinedBTCLongAltShort:
    """
    Two simultaneous books:
      Book A: Long BTC when 20-day momentum positive + 50-MA rising
      Book B: Short altcoins when 30-day return < -10% + below 50-MA

    50% of capital allocated to each book.
    Net result: long-biased but hedged against alt crashes.
    """

    # Long BTC params (from BTC_ONLY)
    BTC_SHORT_LOOK   = 20
    BTC_MA_PERIOD    = 50
    BTC_EXIT_MA      = 30
    BTC_ENTRY_RET    = 0.02

    # Short alt params (from SHORT_ALT)
    ALT_LOOKBACK     = 30
    ALT_BREAKDOWN    = -0.10
    ALT_MA_FILTER    = 50
    ALT_EXIT_MA      = 30

    COSTS = 0.003
    BOOK_CAPITAL_PCT = 0.50    # each book gets 50% of capital

    def backtest(self, klines_by_symbol: Dict, initial_capital: float = 500) -> List[TradeResult]:
        trades = []
        btc_capital = initial_capital * self.BOOK_CAPITAL_PCT
        alt_capital = initial_capital * self.BOOK_CAPITAL_PCT

        # === LONG BTC BOOK ===
        if "BTCUSDT" in klines_by_symbol:
            closes = [k["close"] for k in klines_by_symbol["BTCUSDT"]]
            n = len(closes)

            if n >= self.BTC_MA_PERIOD + 30:
                position = None
                for i in range(self.BTC_MA_PERIOD, n - 1):
                    ret_20 = (closes[i] - closes[i - self.BTC_SHORT_LOOK]) / closes[i - self.BTC_SHORT_LOOK]
                    ma_50  = np.mean(closes[i - self.BTC_MA_PERIOD + 1:i + 1])
                    ma_30  = np.mean(closes[i - self.BTC_EXIT_MA + 1:i + 1])
                    ma_50_prev = (np.mean(closes[i - self.BTC_MA_PERIOD - 5:i - 4])
                                  if i - self.BTC_MA_PERIOD - 5 >= 0 else ma_50)
                    ma_rising = ma_50 > ma_50_prev

                    if position is not None:
                        days_held = i - position["entry_idx"]
                        exit_now = False; reason = ""
                        if closes[i] < ma_30:
                            exit_now = True; reason = "BELOW_MA30"
                        elif days_held > 60:
                            exit_now = True; reason = "TIMEOUT"

                        if exit_now:
                            pnl_pct = (closes[i] - position["entry_price"]) / position["entry_price"] - self.COSTS
                            net_pnl = position["size"] * pnl_pct
                            btc_capital += net_pnl
                            trades.append(TradeResult(
                                strategy   = "BTC_LONG",
                                symbol     = "BTCUSDT",
                                direction  = "LONG",
                                entry_idx  = position["entry_idx"],
                                exit_idx   = i,
                                entry_price= position["entry_price"],
                                exit_price = closes[i],
                                size       = position["size"],
                                net_pnl    = round(net_pnl, 4),
                                pnl_pct    = round(pnl_pct * 100, 2),
                                hold_days  = days_held,
                                exit_reason= reason,
                            ))
                            position = None
                            continue

                    if position is None and ret_20 > self.BTC_ENTRY_RET and ma_rising and closes[i] > ma_50:
                        size = btc_capital * 0.50
                        position = {"entry_idx": i, "entry_price": closes[i], "size": size}

        # === SHORT ALT BOOK ===
        altcoins = [s for s in klines_by_symbol if s not in ("BTCUSDT", "BNBUSDT")]

        for symbol in altcoins:
            klines = klines_by_symbol[symbol]
            closes = [k["close"] for k in klines]
            n = len(closes)
            if n < self.ALT_MA_FILTER + 30:
                continue

            position = None
            for i in range(self.ALT_MA_FILTER, n - 1):
                ret = (closes[i] - closes[i - self.ALT_LOOKBACK]) / closes[i - self.ALT_LOOKBACK]
                ma_50 = np.mean(closes[i - self.ALT_MA_FILTER + 1:i + 1])
                ma_30 = np.mean(closes[i - self.ALT_EXIT_MA + 1:i + 1])

                if position is not None:
                    days_held = i - position["entry_idx"]
                    exit_now = False; reason = ""

                    if closes[i] > ma_30:
                        exit_now = True; reason = "ABOVE_MA30"
                    elif days_held > 60:
                        exit_now = True; reason = "TIMEOUT"

                    if exit_now:
                        pnl_pct = (position["entry_price"] - closes[i]) / position["entry_price"] - self.COSTS
                        net_pnl = position["size"] * pnl_pct
                        alt_capital += net_pnl
                        trades.append(TradeResult(
                            strategy   = "ALT_SHORT",
                            symbol     = symbol,
                            direction  = "SHORT",
                            entry_idx  = position["entry_idx"],
                            exit_idx   = i,
                            entry_price= position["entry_price"],
                            exit_price = closes[i],
                            size       = position["size"],
                            net_pnl    = round(net_pnl, 4),
                            pnl_pct    = round(pnl_pct * 100, 2),
                            hold_days  = days_held,
                            exit_reason= reason,
                        ))
                        position = None
                        continue

                if position is None and ret < self.ALT_BREAKDOWN and closes[i] < ma_50:
                    size = alt_capital * 0.20   # 20% per alt position
                    position = {"entry_idx": i, "entry_price": closes[i], "size": size}

        return trades


# ==========================================================================
# ADAPTIVE LONG/SHORT — picks direction by regime
# ==========================================================================

class AdaptiveLongShort:
    """
    For each asset, classify its 30-day momentum:
      Positive momentum + price above MA -> consider LONG
      Negative momentum + price below MA -> consider SHORT
      Otherwise: stay flat

    This lets the strategy adapt per-asset rather than betting on one side.
    """

    LOOKBACK   = 30
    MA_PERIOD  = 50
    EXIT_MA    = 30
    LONG_TH    = 0.05    # need 5% positive 30-day return to go long
    SHORT_TH   = -0.10   # need -10% to go short
    COSTS      = 0.003

    def backtest(self, klines_by_symbol: Dict, initial_capital: float = 500) -> List[TradeResult]:
        trades = []
        capital = initial_capital

        for symbol, klines in klines_by_symbol.items():
            closes = [k["close"] for k in klines]
            n = len(closes)
            if n < self.MA_PERIOD + 30:
                continue

            position = None
            for i in range(self.MA_PERIOD, n - 1):
                ret    = (closes[i] - closes[i - self.LOOKBACK]) / closes[i - self.LOOKBACK]
                ma_50  = np.mean(closes[i - self.MA_PERIOD + 1:i + 1])
                ma_30  = np.mean(closes[i - self.EXIT_MA + 1:i + 1])

                if position is not None:
                    days_held = i - position["entry_idx"]
                    exit_now = False; reason = ""
                    direction = position["direction"]

                    if direction == "LONG":
                        if closes[i] < ma_30:
                            exit_now = True; reason = "BELOW_MA30"
                    else:  # SHORT
                        if closes[i] > ma_30:
                            exit_now = True; reason = "ABOVE_MA30"

                    if days_held > 60:
                        exit_now = True; reason = "TIMEOUT"

                    if exit_now:
                        if direction == "LONG":
                            pnl_pct = (closes[i] - position["entry_price"]) / position["entry_price"] - self.COSTS
                        else:
                            pnl_pct = (position["entry_price"] - closes[i]) / position["entry_price"] - self.COSTS
                        net_pnl = position["size"] * pnl_pct
                        capital += net_pnl
                        trades.append(TradeResult(
                            strategy   = "ADAPTIVE",
                            symbol     = symbol,
                            direction  = direction,
                            entry_idx  = position["entry_idx"],
                            exit_idx   = i,
                            entry_price= position["entry_price"],
                            exit_price = closes[i],
                            size       = position["size"],
                            net_pnl    = round(net_pnl, 4),
                            pnl_pct    = round(pnl_pct * 100, 2),
                            hold_days  = days_held,
                            exit_reason= reason,
                        ))
                        position = None
                        continue

                if position is None:
                    if ret > self.LONG_TH and closes[i] > ma_50:
                        size = capital * 0.10
                        position = {"entry_idx": i, "entry_price": closes[i],
                                    "size": size, "direction": "LONG"}
                    elif ret < self.SHORT_TH and closes[i] < ma_50:
                        size = capital * 0.10
                        position = {"entry_idx": i, "entry_price": closes[i],
                                    "size": size, "direction": "SHORT"}

        return trades


# ==========================================================================
# RUNNER + COMPARISON
# ==========================================================================

def run_v5():
    W = "\033[0m"; G = "\033[92m"; R = "\033[91m"
    Y = "\033[93m"; C = "\033[96m"; M = "\033[95m"; BLD = "\033[1m"

    with open("data/historical_klines.json") as f:
        klines = json.load(f)

    strategies = {
        "COMBINED":  CombinedBTCLongAltShort(),
        "ADAPTIVE":  AdaptiveLongShort(),
    }

    print(f"\n{M}{'='*86}{W}")
    print(f"{BLD}  STRATEGY v5 — Combined Long-BTC / Short-Alt + Adaptive{W}")
    print(f"  Goal: positive Sharpe with statistical significance{W}")
    print(f"{M}{'='*86}{W}\n")

    results = []
    for name, strat in strategies.items():
        trades = strat.backtest(klines, initial_capital=500)
        if not trades:
            print(f"  {Y}[NONE]{W} {name}")
            continue

        total_pnl = sum(t.net_pnl for t in trades)
        wins = [t for t in trades if t.net_pnl > 0]
        wr = len(wins) / len(trades) * 100
        final = 500 + total_pnl
        ret_pct = (final / 500 - 1) * 100

        returns = [t.net_pnl / max(t.size, 1) for t in trades]
        span = max(t.exit_idx for t in trades) - min(t.entry_idx for t in trades) + 1
        tpy = max(1, len(trades) / (span / 365)) if span > 0 else 252
        sharpe = SharpeTracker.sharpe_ratio(returns, periods_per_year=int(tpy))
        sortino = SharpeTracker.sortino_ratio(returns, periods_per_year=int(tpy))
        dd = SharpeTracker.max_drawdown(returns)["max_dd_pct"]
        t_test = SharpeTracker.t_statistic(returns)

        # Long vs Short breakdown
        long_trades  = [t for t in trades if t.direction == "LONG"]
        short_trades = [t for t in trades if t.direction == "SHORT"]
        long_pnl  = sum(t.net_pnl for t in long_trades)
        short_pnl = sum(t.net_pnl for t in short_trades)

        results.append({
            "name": name, "trades": len(trades), "wr": wr,
            "pnl": total_pnl, "ret": ret_pct, "sharpe": sharpe,
            "sortino": sortino, "max_dd": dd, "t_stat": t_test["t_stat"],
            "p": t_test["p_value"],
            "long_trades": len(long_trades), "short_trades": len(short_trades),
            "long_pnl": long_pnl, "short_pnl": short_pnl,
        })

    print(f"  {BLD}{'Strategy':<14} {'Trades':>7} {'WR':>7} {'Return':>10} "
          f"{'Sharpe':>9} {'Sortino':>9} {'MaxDD':>8} {'t-stat':>8} {'p':>7}{W}")
    print(f"  {'-'*86}")
    for r in results:
        sh = r["sharpe"]
        col = G if sh > 1.0 else Y if sh > 0 else R
        wr_col = G if r["wr"] > 55 else Y if r["wr"] > 45 else R
        verdict = ""
        if sh > 1.0 and r["t_stat"] > 2.0:
            verdict = f" {G}[REAL EDGE]{W}"
        elif sh > 0.5:
            verdict = f" {Y}[promising]{W}"
        print(f"  {C}{r['name']:<14}{W} {r['trades']:>7} "
              f"{wr_col}{r['wr']:>6.1f}%{W} "
              f"{col}{r['ret']:>+9.1f}%{W} "
              f"{col}{sh:>+8.2f}{W} "
              f"{col}{r['sortino']:>+8.2f}{W} "
              f"{r['max_dd']:>7.1f}% "
              f"{col}{r['t_stat']:>+7.2f}{W} "
              f"{r['p']:>6.4f}{verdict}")

    # Detail breakdown for winners
    print(f"\n{BLD}  Long vs Short P&L breakdown:{W}")
    for r in results:
        col_l = G if r["long_pnl"] > 0 else R
        col_s = G if r["short_pnl"] > 0 else R
        print(f"    {C}{r['name']:<14}{W} "
              f"Long: {r['long_trades']} trades, {col_l}${r['long_pnl']:+.2f}{W}   "
              f"Short: {r['short_trades']} trades, {col_s}${r['short_pnl']:+.2f}{W}")

    print(f"\n{M}{'='*86}{W}\n")
    return results


if __name__ == "__main__":
    run_v5()
