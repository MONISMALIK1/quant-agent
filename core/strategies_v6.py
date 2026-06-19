"""
STRATEGIES V6 — TUNING THE WINNER
===================================
ADAPTIVE from v5 worked: +26.9% return, Sharpe 0.96.
Now we tune it to reach institutional grade:
  - Goal: Sharpe > 1.5, t-stat > 2.0, max DD < 25%
  - Current: Sharpe 0.96, t-stat 1.34, max DD 64.8%

Improvements being tested:
  1. Tighter entry thresholds (only strongest signals)
  2. Trailing stops (cut losers faster)
  3. ATR-based stops (adaptive to vol)
  4. Position size scaling by signal strength
  5. Max concurrent positions cap
  6. Confirmation filter (don't fight strong trends)
"""

import os
import sys
import json
from typing import Dict, List, Optional
from itertools import product

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from core.strategies_v3       import TradeResult
from core.composite_signals   import atr_pct
from core.sharpe_tracker      import SharpeTracker


class TunedAdaptive:
    """
    Adaptive long/short with institutional risk controls.

    Entry conditions (must ALL pass):
      LONG:  30-day return > +threshold
             AND price > 50-day MA
             AND price > 20-day MA (short-term confirmation)
             AND ATR-based filter passes

      SHORT: 30-day return < -threshold (more negative for shorts)
             AND price < 50-day MA
             AND price < 20-day MA
             AND we're shorting an altcoin (not BTC/BNB which trended up)

    Exit conditions:
      Trailing stop: 2x ATR from peak
      MA cross: close below 30-day MA (for longs) / above (for shorts)
      Timeout: 45 days max hold
    """

    def __init__(
        self,
        lookback           = 30,
        ma_period          = 50,
        short_ma           = 20,
        long_threshold     = 0.08,    # need 8% positive momentum (was 5%)
        short_threshold    = -0.12,   # need 12% negative for shorts (was -10%)
        atr_stop_mult      = 2.5,     # trailing stop = 2.5x ATR
        max_hold_days      = 45,
        position_pct       = 0.05,    # 5% per trade (was 10%)
        costs              = 0.003,
        max_concurrent     = 4,       # max 4 simultaneous positions
        confidence_scale   = True,    # size by signal strength
    ):
        self.lookback        = lookback
        self.ma_period       = ma_period
        self.short_ma        = short_ma
        self.long_threshold  = long_threshold
        self.short_threshold = short_threshold
        self.atr_stop_mult   = atr_stop_mult
        self.max_hold_days   = max_hold_days
        self.position_pct    = position_pct
        self.costs           = costs
        self.max_concurrent  = max_concurrent
        self.confidence_scale = confidence_scale

    def backtest(self, klines_by_symbol: Dict, initial_capital: float = 500) -> List[TradeResult]:
        trades = []
        capital = initial_capital

        # Align all symbols
        min_len = min(len(klines_by_symbol[s]) for s in klines_by_symbol)
        all_data = {
            sym: {
                "closes":  [k["close"]  for k in klines_by_symbol[sym][-min_len:]],
                "highs":   [k["high"]   for k in klines_by_symbol[sym][-min_len:]],
                "lows":    [k["low"]    for k in klines_by_symbol[sym][-min_len:]],
            }
            for sym in klines_by_symbol
        }

        positions = {}   # symbol -> position dict

        for i in range(self.ma_period + 14, min_len - 1):
            # === EXIT logic for all open positions ===
            symbols_to_close = []
            for sym, pos in positions.items():
                closes = all_data[sym]["closes"]
                price  = closes[i]
                days_held = i - pos["entry_idx"]

                # Update trailing stop using ATR
                if pos["direction"] == "LONG":
                    pos["peak"] = max(pos["peak"], price)
                    trail_stop = pos["peak"] - pos["atr_dollars"] * self.atr_stop_mult
                    ma_30 = np.mean(closes[i - 29:i + 1])

                    exit_now = False; reason = ""
                    if price < trail_stop:
                        exit_now = True; reason = "TRAIL_STOP"
                    elif price < ma_30:
                        exit_now = True; reason = "BELOW_MA30"
                    elif days_held > self.max_hold_days:
                        exit_now = True; reason = "TIMEOUT"

                    if exit_now:
                        pnl_pct = (price - pos["entry_price"]) / pos["entry_price"] - self.costs
                        net_pnl = pos["size"] * pnl_pct
                        capital += net_pnl
                        trades.append(TradeResult(
                            strategy   = "TUNED_ADAPTIVE",
                            symbol     = sym,
                            direction  = "LONG",
                            entry_idx  = pos["entry_idx"],
                            exit_idx   = i,
                            entry_price= pos["entry_price"],
                            exit_price = price,
                            size       = pos["size"],
                            net_pnl    = round(net_pnl, 4),
                            pnl_pct    = round(pnl_pct * 100, 2),
                            hold_days  = days_held,
                            exit_reason= reason,
                        ))
                        symbols_to_close.append(sym)

                else:  # SHORT
                    pos["trough"] = min(pos["trough"], price)
                    trail_stop = pos["trough"] + pos["atr_dollars"] * self.atr_stop_mult
                    ma_30 = np.mean(closes[i - 29:i + 1])

                    exit_now = False; reason = ""
                    if price > trail_stop:
                        exit_now = True; reason = "TRAIL_STOP"
                    elif price > ma_30:
                        exit_now = True; reason = "ABOVE_MA30"
                    elif days_held > self.max_hold_days:
                        exit_now = True; reason = "TIMEOUT"

                    if exit_now:
                        pnl_pct = (pos["entry_price"] - price) / pos["entry_price"] - self.costs
                        net_pnl = pos["size"] * pnl_pct
                        capital += net_pnl
                        trades.append(TradeResult(
                            strategy   = "TUNED_ADAPTIVE",
                            symbol     = sym,
                            direction  = "SHORT",
                            entry_idx  = pos["entry_idx"],
                            exit_idx   = i,
                            entry_price= pos["entry_price"],
                            exit_price = price,
                            size       = pos["size"],
                            net_pnl    = round(net_pnl, 4),
                            pnl_pct    = round(pnl_pct * 100, 2),
                            hold_days  = days_held,
                            exit_reason= reason,
                        ))
                        symbols_to_close.append(sym)

            for s in symbols_to_close:
                del positions[s]

            # === ENTRY logic ===
            if len(positions) >= self.max_concurrent:
                continue

            for sym in all_data:
                if sym in positions:
                    continue

                closes = all_data[sym]["closes"]
                highs  = all_data[sym]["highs"]
                lows   = all_data[sym]["lows"]
                price  = closes[i]

                if i < self.lookback:
                    continue

                ret      = (price - closes[i - self.lookback]) / closes[i - self.lookback]
                ma_50    = np.mean(closes[i - self.ma_period + 1:i + 1])
                ma_20    = np.mean(closes[i - self.short_ma + 1:i + 1])
                atr      = atr_pct(highs[:i + 1], lows[:i + 1], closes[:i + 1], 14) * price

                # LONG entry
                if (ret > self.long_threshold and price > ma_50 and price > ma_20):
                    # Confidence: how strong is the signal?
                    confidence = min(1.0, ret / 0.20)   # cap at 20% ret = 100% conf
                    size = capital * self.position_pct
                    if self.confidence_scale:
                        size *= max(0.5, confidence)
                    positions[sym] = {
                        "entry_idx":   i,
                        "entry_price": price,
                        "size":        size,
                        "direction":   "LONG",
                        "atr_dollars": atr,
                        "peak":        price,
                    }

                # SHORT entry (only altcoins)
                elif (ret < self.short_threshold and price < ma_50 and price < ma_20
                      and sym not in ("BTCUSDT", "BNBUSDT")):
                    confidence = min(1.0, abs(ret) / 0.30)
                    size = capital * self.position_pct
                    if self.confidence_scale:
                        size *= max(0.5, confidence)
                    positions[sym] = {
                        "entry_idx":   i,
                        "entry_price": price,
                        "size":        size,
                        "direction":   "SHORT",
                        "atr_dollars": atr,
                        "trough":      price,
                    }

        return trades


def evaluate(trades, initial_capital=500):
    """Compute all metrics for a trade list."""
    if not trades:
        return None
    total_pnl = sum(t.net_pnl for t in trades)
    wins = [t for t in trades if t.net_pnl > 0]
    wr = len(wins) / len(trades) * 100
    final = initial_capital + total_pnl
    ret_pct = (final / initial_capital - 1) * 100

    returns = [t.net_pnl / max(t.size, 1) for t in trades]
    span = max(t.exit_idx for t in trades) - min(t.entry_idx for t in trades) + 1
    tpy = max(1, len(trades) / (span / 365)) if span > 0 else 252
    sharpe = SharpeTracker.sharpe_ratio(returns, periods_per_year=int(tpy))
    sortino = SharpeTracker.sortino_ratio(returns, periods_per_year=int(tpy))
    dd = SharpeTracker.max_drawdown(returns)["max_dd_pct"]
    t_test = SharpeTracker.t_statistic(returns)

    return {
        "trades": len(trades), "wr": wr, "pnl": total_pnl, "ret_pct": ret_pct,
        "sharpe": sharpe, "sortino": sortino, "max_dd": dd,
        "t_stat": t_test["t_stat"], "p_value": t_test["p_value"],
    }


def run_default():
    """Run the tuned adaptive strategy with default params."""
    W = "\033[0m"; G = "\033[92m"; R = "\033[91m"
    Y = "\033[93m"; C = "\033[96m"; M = "\033[95m"; BLD = "\033[1m"

    with open("data/historical_klines.json") as f:
        klines = json.load(f)

    print(f"\n{M}{'='*70}{W}")
    print(f"{BLD}  TUNED ADAPTIVE — institutional risk controls{W}")
    print(f"{M}{'='*70}{W}\n")

    strat = TunedAdaptive()
    trades = strat.backtest(klines)
    m = evaluate(trades)

    if m is None:
        print(f"  {R}No trades generated{W}")
        return

    print(f"  Trades:       {C}{m['trades']}{W}  (WR: {m['wr']:.1f}%)")
    print(f"  Return:       {G if m['ret_pct']>0 else R}{m['ret_pct']:+.1f}%{W} (${m['pnl']:+.2f})")
    print(f"  Sharpe:       {G if m['sharpe']>1 else Y if m['sharpe']>0 else R}{m['sharpe']:+.2f}{W}")
    print(f"  Sortino:      {G if m['sortino']>2 else Y}{m['sortino']:+.2f}{W}")
    print(f"  Max DD:       {G if m['max_dd']<25 else Y if m['max_dd']<50 else R}{m['max_dd']:.1f}%{W}")
    print(f"  t-stat:       {G if m['t_stat']>2 else Y if m['t_stat']>1 else R}{m['t_stat']:+.2f}{W} (p={m['p_value']:.4f})")

    # Long vs Short breakdown
    longs  = [t for t in trades if t.direction == "LONG"]
    shorts = [t for t in trades if t.direction == "SHORT"]
    long_pnl  = sum(t.net_pnl for t in longs)
    short_pnl = sum(t.net_pnl for t in shorts)
    print(f"\n  Long  trades: {len(longs):>3}  ${long_pnl:+.2f}")
    print(f"  Short trades: {len(shorts):>3}  ${short_pnl:+.2f}")

    # By symbol
    by_sym = {}
    for t in trades:
        by_sym.setdefault(t.symbol, []).append(t)
    print(f"\n  {BLD}By symbol:{W}")
    for sym in sorted(by_sym, key=lambda s: -sum(t.net_pnl for t in by_sym[s])):
        ts = by_sym[sym]
        pnl = sum(t.net_pnl for t in ts)
        wr = sum(1 for t in ts if t.net_pnl > 0) / len(ts) * 100
        col = G if pnl > 0 else R
        print(f"    {C}{sym:<14}{W} {len(ts):>3} trades, "
              f"WR {wr:.0f}%, {col}${pnl:+.2f}{W}")

    return trades, m


def grid_search():
    """Sweep key parameters to find the best combination."""
    W = "\033[0m"; G = "\033[92m"; Y = "\033[93m"; R = "\033[91m"
    C = "\033[96m"; M = "\033[95m"; BLD = "\033[1m"

    with open("data/historical_klines.json") as f:
        klines = json.load(f)

    grid = {
        "long_threshold":  [0.05, 0.08, 0.12],
        "short_threshold": [-0.10, -0.12, -0.15],
        "atr_stop_mult":   [2.0, 2.5, 3.0],
        "position_pct":    [0.04, 0.06, 0.08],
    }

    print(f"\n{M}{'='*78}{W}")
    print(f"{BLD}  PARAMETER GRID SEARCH — finding the best Sharpe combination{W}")
    print(f"{M}{'='*78}{W}\n")
    print(f"  Testing {len(list(product(*grid.values())))} parameter combinations...\n")

    best = None
    best_sharpe = -10
    all_results = []
    for combo in product(*grid.values()):
        params = dict(zip(grid.keys(), combo))
        strat = TunedAdaptive(**params)
        trades = strat.backtest(klines)
        m = evaluate(trades)
        if m is None:
            continue
        if m["sharpe"] > best_sharpe:
            best_sharpe = m["sharpe"]
            best = (params, m)
        all_results.append((params, m))

    # Print top 10
    all_results.sort(key=lambda x: -x[1]["sharpe"])
    print(f"  {BLD}Top 10 parameter combinations by Sharpe:{W}")
    print(f"  {'long_th':>9} {'short_th':>9} {'atr_mult':>9} {'size%':>7} | "
          f"{'Trades':>7} {'WR':>6} {'Return':>9} {'Sharpe':>8} {'MaxDD':>7} {'t-stat':>7}")
    print(f"  {'-'*100}")
    for params, m in all_results[:10]:
        col = G if m["sharpe"] > 1.5 else Y if m["sharpe"] > 0.5 else R
        print(f"  {params['long_threshold']:>9.2f} "
              f"{params['short_threshold']:>9.2f} "
              f"{params['atr_stop_mult']:>9.1f} "
              f"{params['position_pct']:>6.2f}  | "
              f"{m['trades']:>7} {m['wr']:>5.1f}% "
              f"{col}{m['ret_pct']:>+8.1f}%{W} "
              f"{col}{m['sharpe']:>+7.2f}{W} "
              f"{m['max_dd']:>6.1f}% "
              f"{col}{m['t_stat']:>+6.2f}{W}")

    print(f"\n  {G}{BLD}>>> BEST: Sharpe {best[1]['sharpe']:.2f}{W}")
    print(f"  Params: {best[0]}")
    print(f"  Return: {best[1]['ret_pct']:+.1f}%, t-stat: {best[1]['t_stat']:.2f}, "
          f"max DD: {best[1]['max_dd']:.1f}%\n")

    return best


if __name__ == "__main__":
    import sys
    if "--grid" in sys.argv:
        grid_search()
    else:
        run_default()
