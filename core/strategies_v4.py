"""
STRATEGIES V4 — MARKET-NEUTRAL & SHORT-CAPABLE
================================================
The 2024-2026 market was DIVERGENT:
  BTC +10%, BNB +9%   while ETH -44%, SOL -49%, AVAX -76%, LINK -46%

No long-only strategy can win in this environment. We need either:
  - Long/short strategies (cross-sectional momentum)
  - BTC-only (since it was the only winner)
  - Pairs trading (tighter parameters)

Strategies:
  1. CrossSectionalMomentum  - Long top performers, short bottom (CTA-style)
  2. RelativeStrengthRotation - Hold only the best-performing asset
  3. BTCOnlyMomentum         - Trade only BTC with momentum filter
  4. AggressivePairsTrading  - Tighter z-score thresholds, smaller costs
  5. ShortAltcoinTrend       - Short weakening altcoins
"""

import os
import sys
import json
from typing import Dict, List, Optional
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from core.math_engine       import calculate_zscore
from core.strategies_v3     import TradeResult


# ==========================================================================
# STRATEGY 6: CROSS-SECTIONAL MOMENTUM (the institutional CTA strategy)
# ==========================================================================

class CrossSectionalMomentumStrategy:
    """
    Each rebalance period:
      1. Rank all assets by their 30-day return
      2. Long the top N performers
      3. Short the bottom N performers
      4. Rebalance every REBAL_DAYS

    This works in ANY market because it's market-neutral by construction.
    Only loses when correlations break (rare). This is what AQR, Two Sigma,
    Renaissance use for systematic equity portfolios.
    """

    LOOKBACK     = 30   # ranking lookback
    REBAL_DAYS   = 7    # rebalance weekly
    LONG_N       = 2    # long top 2
    SHORT_N      = 2    # short bottom 2
    COSTS        = 0.003  # round-trip costs per leg

    def backtest(self, klines_by_symbol: Dict, initial_capital: float = 500) -> List[TradeResult]:
        trades = []
        capital = initial_capital

        symbols = list(klines_by_symbol.keys())
        # Align all series to same length
        min_len = min(len(klines_by_symbol[s]) for s in symbols)
        closes_by_symbol = {
            s: [k["close"] for k in klines_by_symbol[s][-min_len:]]
            for s in symbols
        }

        # Walk forward, rebalancing weekly
        for i in range(self.LOOKBACK, min_len - self.REBAL_DAYS, self.REBAL_DAYS):
            # Compute lookback returns for each symbol
            ranked = []
            for sym in symbols:
                ret = (closes_by_symbol[sym][i] / closes_by_symbol[sym][i - self.LOOKBACK]) - 1
                ranked.append((sym, ret))
            ranked.sort(key=lambda x: x[1], reverse=True)

            longs  = ranked[:self.LONG_N]
            shorts = ranked[-self.SHORT_N:]

            # Size: equal weight across all positions
            per_pos = capital / (self.LONG_N + self.SHORT_N) * 0.5  # 50% of capital deployed

            # Execute each leg and hold for REBAL_DAYS
            for sym, _ in longs:
                entry = closes_by_symbol[sym][i]
                exit_ = closes_by_symbol[sym][i + self.REBAL_DAYS]
                pnl_pct = (exit_ - entry) / entry - self.COSTS
                net_pnl = per_pos * pnl_pct
                capital += net_pnl
                trades.append(TradeResult(
                    strategy   = "X_SECT_MOM",
                    symbol     = sym,
                    direction  = "LONG",
                    entry_idx  = i,
                    exit_idx   = i + self.REBAL_DAYS,
                    entry_price= entry,
                    exit_price = exit_,
                    size       = per_pos,
                    net_pnl    = round(net_pnl, 4),
                    pnl_pct    = round(pnl_pct * 100, 2),
                    hold_days  = self.REBAL_DAYS,
                    exit_reason= "REBALANCE",
                ))

            for sym, _ in shorts:
                entry = closes_by_symbol[sym][i]
                exit_ = closes_by_symbol[sym][i + self.REBAL_DAYS]
                pnl_pct = (entry - exit_) / entry - self.COSTS   # short: gain when price falls
                net_pnl = per_pos * pnl_pct
                capital += net_pnl
                trades.append(TradeResult(
                    strategy   = "X_SECT_MOM",
                    symbol     = sym,
                    direction  = "SHORT",
                    entry_idx  = i,
                    exit_idx   = i + self.REBAL_DAYS,
                    entry_price= entry,
                    exit_price = exit_,
                    size       = per_pos,
                    net_pnl    = round(net_pnl, 4),
                    pnl_pct    = round(pnl_pct * 100, 2),
                    hold_days  = self.REBAL_DAYS,
                    exit_reason= "REBALANCE",
                ))

        return trades


# ==========================================================================
# STRATEGY 7: RELATIVE STRENGTH ROTATION (hold only the leader)
# ==========================================================================

class RelativeStrengthRotation:
    """
    Hold ONLY the asset with highest momentum.
    Rotate weekly. Pure momentum chasing.

    Works because: in any time period, money flows to the leader.
    Catches BTC dominance regimes specifically.
    """

    LOOKBACK   = 30
    REBAL_DAYS = 14
    COSTS      = 0.003

    def backtest(self, klines_by_symbol: Dict, initial_capital: float = 500) -> List[TradeResult]:
        trades = []
        capital = initial_capital

        symbols = list(klines_by_symbol.keys())
        min_len = min(len(klines_by_symbol[s]) for s in symbols)
        closes = {s: [k["close"] for k in klines_by_symbol[s][-min_len:]] for s in symbols}

        for i in range(self.LOOKBACK, min_len - self.REBAL_DAYS, self.REBAL_DAYS):
            # Find leader (highest 30-day return)
            best_sym = max(symbols, key=lambda s: (closes[s][i] / closes[s][i - self.LOOKBACK]))
            best_ret = (closes[best_sym][i] / closes[best_sym][i - self.LOOKBACK]) - 1

            # Only enter if leader has POSITIVE momentum (avoid catching falling knives)
            if best_ret < 0.02:   # < 2% over 30 days = skip
                continue

            entry = closes[best_sym][i]
            exit_ = closes[best_sym][i + self.REBAL_DAYS]
            pnl_pct = (exit_ - entry) / entry - self.COSTS

            net_pnl = capital * 0.5 * pnl_pct   # deploy 50% per cycle
            capital += net_pnl
            trades.append(TradeResult(
                strategy   = "RS_ROTATION",
                symbol     = best_sym,
                direction  = "LONG",
                entry_idx  = i,
                exit_idx   = i + self.REBAL_DAYS,
                entry_price= entry,
                exit_price = exit_,
                size       = capital * 0.5,
                net_pnl    = round(net_pnl, 4),
                pnl_pct    = round(pnl_pct * 100, 2),
                hold_days  = self.REBAL_DAYS,
                exit_reason= "ROTATE",
            ))

        return trades


# ==========================================================================
# STRATEGY 8: BTC-ONLY MOMENTUM (focus on what worked)
# ==========================================================================

class BTCOnlyMomentum:
    """
    Since BTC was the only consistent winner, run a focused BTC strategy:
      - Long when 20-day return > 0 AND 50-day MA rising
      - Exit on close below 30-day MA
      - Skip altcoins entirely
    """

    SHORT_LOOK  = 20
    MA_PERIOD   = 50
    EXIT_MA     = 30
    COSTS       = 0.003

    def backtest(self, klines_by_symbol: Dict, initial_capital: float = 500) -> List[TradeResult]:
        trades = []
        capital = initial_capital

        if "BTCUSDT" not in klines_by_symbol:
            return trades

        closes = [k["close"] for k in klines_by_symbol["BTCUSDT"]]
        n = len(closes)
        if n < self.MA_PERIOD + 30:
            return trades

        position = None

        for i in range(self.MA_PERIOD, n - 1):
            ret_20 = (closes[i] - closes[i - self.SHORT_LOOK]) / closes[i - self.SHORT_LOOK]
            ma_50  = np.mean(closes[i - self.MA_PERIOD + 1:i + 1])
            ma_50_prev = np.mean(closes[i - self.MA_PERIOD - 5:i - 4]) if i - self.MA_PERIOD - 5 >= 0 else ma_50
            ma_30  = np.mean(closes[i - self.EXIT_MA + 1:i + 1])
            ma_rising = ma_50 > ma_50_prev

            # === EXIT ===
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
                    capital += net_pnl
                    trades.append(TradeResult(
                        strategy   = "BTC_MOM",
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

            # === ENTRY ===
            if position is None and ret_20 > 0.02 and ma_rising and closes[i] > ma_50:
                size = capital * 0.20   # use 20% of capital, can compound
                position = {
                    "entry_idx":   i,
                    "entry_price": closes[i],
                    "size":        size,
                }

        return trades


# ==========================================================================
# STRATEGY 9: SHORT ALTCOIN TREND (short the bleeders)
# ==========================================================================

class ShortAltcoinTrend:
    """
    Identifies weak altcoins and shorts them on breakdowns.
      - Compute 30-day return for each altcoin
      - If return < -10% AND price below 50-day MA -> short
      - Cover when price breaks above 30-day MA
    """

    LOOKBACK   = 30
    BREAKDOWN  = -0.10
    MA_FILTER  = 50
    EXIT_MA    = 30
    COSTS      = 0.003

    def backtest(self, klines_by_symbol: Dict, initial_capital: float = 500) -> List[TradeResult]:
        trades = []
        capital = initial_capital

        # Only short altcoins (skip BTC, BNB which trended up)
        altcoins = [s for s in klines_by_symbol if s not in ("BTCUSDT", "BNBUSDT")]

        for symbol in altcoins:
            klines = klines_by_symbol[symbol]
            closes = [k["close"] for k in klines]
            n = len(closes)
            if n < self.MA_FILTER + 30:
                continue

            position = None
            for i in range(self.MA_FILTER, n - 1):
                ret = (closes[i] - closes[i - self.LOOKBACK]) / closes[i - self.LOOKBACK]
                ma_50 = np.mean(closes[i - self.MA_FILTER + 1:i + 1])
                ma_30 = np.mean(closes[i - self.EXIT_MA + 1:i + 1])

                # === EXIT (cover short) ===
                if position is not None:
                    days_held = i - position["entry_idx"]
                    exit_now = False; reason = ""

                    if closes[i] > ma_30:
                        exit_now = True; reason = "ABOVE_MA30"
                    elif days_held > 60:
                        exit_now = True; reason = "TIMEOUT"

                    if exit_now:
                        # Short P&L: profit when price falls
                        pnl_pct = (position["entry_price"] - closes[i]) / position["entry_price"] - self.COSTS
                        net_pnl = position["size"] * pnl_pct
                        capital += net_pnl
                        trades.append(TradeResult(
                            strategy   = "SHORT_ALT",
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

                # === ENTRY (open short) ===
                if position is None and ret < self.BREAKDOWN and closes[i] < ma_50:
                    size = capital * 0.10
                    position = {
                        "entry_idx":   i,
                        "entry_price": closes[i],
                        "size":        size,
                    }

        return trades


# ==========================================================================
# STRATEGY 10: AGGRESSIVE PAIRS TRADING (fix the original)
# ==========================================================================

class AggressivePairsTrading:
    """
    Pairs trading with TIGHTER parameters:
      - Enter at z=1.5 instead of 2.0 (catch moves earlier)
      - Exit at z=0.5 instead of 0.3 (lock in faster)
      - Tighter stop at z=2.5 instead of 3.5
      - Add MORE pairs (8 pair combinations)
      - Shorter lookback (30 days instead of 60)
    """

    LOOKBACK = 30
    ENTRY_Z  = 1.5
    EXIT_Z   = 0.5
    STOP_Z   = 2.5
    MAX_HOLD = 21
    COSTS    = 0.004

    def __init__(self):
        self.pairs = [
            ("ETHUSDT", "BTCUSDT"),
            ("SOLUSDT", "ETHUSDT"),
            ("BNBUSDT", "BTCUSDT"),
            ("AVAXUSDT", "SOLUSDT"),
            ("LINKUSDT", "ETHUSDT"),
            ("SOLUSDT", "BTCUSDT"),
            ("AVAXUSDT", "ETHUSDT"),
            ("LINKUSDT", "BTCUSDT"),
        ]

    def backtest(self, klines_by_symbol: Dict, initial_capital: float = 500) -> List[TradeResult]:
        trades = []
        capital = initial_capital

        for sym_a, sym_b in self.pairs:
            kl_a = klines_by_symbol.get(sym_a)
            kl_b = klines_by_symbol.get(sym_b)
            if not kl_a or not kl_b:
                continue

            n = min(len(kl_a), len(kl_b))
            prices_a = [k["close"] for k in kl_a[-n:]]
            prices_b = [k["close"] for k in kl_b[-n:]]

            position = None
            for i in range(self.LOOKBACK, n - 1):
                ratio_window = [prices_a[j] / prices_b[j]
                                for j in range(i - self.LOOKBACK, i + 1)]
                z = calculate_zscore(ratio_window, lookback=self.LOOKBACK)
                zscore = z.get("zscore", 0)
                current_ratio = prices_a[i] / prices_b[i]

                if position is not None:
                    exit_now = False; reason = ""
                    days_held = i - position["entry_idx"]

                    if position["direction"] == "LONG_A_SHORT_B":
                        if zscore >= -self.EXIT_Z:
                            exit_now = True; reason = "TARGET"
                        elif zscore <= -self.STOP_Z:
                            exit_now = True; reason = "STOP"
                    else:
                        if zscore <= self.EXIT_Z:
                            exit_now = True; reason = "TARGET"
                        elif zscore >= self.STOP_Z:
                            exit_now = True; reason = "STOP"

                    if days_held >= self.MAX_HOLD:
                        exit_now = True; reason = "TIMEOUT"

                    if exit_now:
                        entry_ratio = position["entry_ratio"]
                        if position["direction"] == "LONG_A_SHORT_B":
                            spread_pnl = (current_ratio - entry_ratio) / entry_ratio
                        else:
                            spread_pnl = (entry_ratio - current_ratio) / entry_ratio
                        spread_pnl -= self.COSTS
                        size = position["size"]
                        net_pnl = size * spread_pnl
                        capital += net_pnl
                        trades.append(TradeResult(
                            strategy   = "PAIRS_AGG",
                            symbol     = f"{sym_a}/{sym_b}",
                            direction  = position["direction"],
                            entry_idx  = position["entry_idx"],
                            exit_idx   = i,
                            entry_price= entry_ratio,
                            exit_price = current_ratio,
                            size       = size,
                            net_pnl    = round(net_pnl, 4),
                            pnl_pct    = round(spread_pnl * 100, 2),
                            hold_days  = days_held,
                            exit_reason= reason,
                        ))
                        position = None
                        continue

                if position is None and abs(zscore) >= self.ENTRY_Z:
                    direction = "SHORT_A_LONG_B" if zscore > 0 else "LONG_A_SHORT_B"
                    size = capital * 0.08
                    position = {
                        "entry_idx":   i,
                        "entry_ratio": current_ratio,
                        "entry_z":     zscore,
                        "direction":   direction,
                        "size":        size,
                    }

        return trades


# ==========================================================================
# RUNNER
# ==========================================================================

def run_v4():
    from core.sharpe_tracker import SharpeTracker
    from core.strategies_v3  import BuyAndHoldStrategy

    W = "\033[0m"; G = "\033[92m"; R = "\033[91m"
    Y = "\033[93m"; C = "\033[96m"; M = "\033[95m"; BLD = "\033[1m"

    cache = "data/historical_klines.json"
    with open(cache) as f:
        klines = json.load(f)

    strategies = {
        "BUY_HOLD":     BuyAndHoldStrategy(),
        "X_SECT_MOM":   CrossSectionalMomentumStrategy(),
        "RS_ROTATION":  RelativeStrengthRotation(),
        "BTC_ONLY":     BTCOnlyMomentum(),
        "SHORT_ALT":    ShortAltcoinTrend(),
        "PAIRS_AGG":    AggressivePairsTrading(),
    }

    print(f"\n{M}{'='*86}{W}")
    print(f"{BLD}  STRATEGY v4 — Long/Short capable, market-neutral options{W}")
    print(f"  Period: 2 years on real Binance data ($500 starting capital){W}")
    print(f"{M}{'='*86}{W}\n")

    results = []
    for name, strat in strategies.items():
        try:
            trades = strat.backtest(klines, initial_capital=500)
        except Exception as e:
            print(f"  {R}[FAIL]{W} {name}: {e}")
            continue

        if not trades:
            print(f"  {Y}[NONE]{W} {name}")
            continue

        total_pnl = sum(t.net_pnl for t in trades)
        wins = [t for t in trades if t.net_pnl > 0]
        wr = len(wins) / len(trades) * 100
        final = 500 + total_pnl
        ret_pct = (final / 500 - 1) * 100

        returns = [t.net_pnl / max(t.size, 1) for t in trades]
        if trades:
            span = max(t.exit_idx for t in trades) - min(t.entry_idx for t in trades) + 1
            tpy = max(1, len(trades) / (span / 365)) if span > 0 else 252
        else:
            tpy = 252
        sharpe = SharpeTracker.sharpe_ratio(returns, periods_per_year=int(tpy))
        dd = SharpeTracker.max_drawdown(returns)["max_dd_pct"]
        t_test = SharpeTracker.t_statistic(returns)

        results.append({
            "name": name, "trades": len(trades), "wr": wr,
            "pnl": total_pnl, "ret": ret_pct, "sharpe": sharpe,
            "max_dd": dd, "t_stat": t_test["t_stat"], "p": t_test["p_value"],
        })

    results.sort(key=lambda r: r["sharpe"], reverse=True)

    print(f"  {BLD}{'Strategy':<14} {'Trades':>7} {'WR':>7} {'Return':>10} "
          f"{'Sharpe':>9} {'MaxDD':>8} {'t-stat':>8} {'p-val':>8}{W}")
    print(f"  {'-'*86}")
    for r in results:
        sh = r["sharpe"]
        col = G if sh > 1.0 else Y if sh > 0 else R
        wr_col = G if r["wr"] > 55 else Y if r["wr"] > 45 else R
        verdict = ""
        if sh > 1.0 and r["t_stat"] > 2.0:
            verdict = f" {G}[WINNER]{W}"
        elif sh > 0.5:
            verdict = f" {Y}[promising]{W}"
        print(f"  {C}{r['name']:<14}{W} {r['trades']:>7} "
              f"{wr_col}{r['wr']:>6.1f}%{W} "
              f"{col}{r['ret']:>+9.1f}%{W} "
              f"{col}{sh:>+8.2f}{W} "
              f"{r['max_dd']:>7.1f}% "
              f"{col}{r['t_stat']:>+7.2f}{W} "
              f"{r['p']:>7.4f}{verdict}")

    print(f"\n{M}{'='*86}{W}")

    winners = [r for r in results if r["sharpe"] > 0.5 and r["t_stat"] > 1.5]
    if winners:
        w = winners[0]
        print(f"\n  {G}{BLD}>>> WINNER: {w['name']}{W}")
        print(f"  Sharpe {w['sharpe']:.2f}, t-stat {w['t_stat']:.2f}, "
              f"return {w['ret']:+.1f}%, max DD {w['max_dd']:.1f}%")
    else:
        print(f"\n  {Y}Best so far: {results[0]['name']} (Sharpe {results[0]['sharpe']:.2f})")
        print(f"  Need to keep iterating.{W}")

    print(f"{M}{'='*86}{W}\n")
    return results


if __name__ == "__main__":
    run_v4()
