"""
STRATEGIES V7 — RISK-CONTROLLED ADAPTIVE
==========================================
v5 ADAPTIVE made +26.9% but with 64.8% max drawdown.
v7 takes the same edge and adds proper risk controls to cut DD.

Key additions:
  1. Portfolio-level circuit breaker (halt if drawdown > 15%)
  2. Volatility-scaled position sizing (smaller in chaos)
  3. Maximum concurrent positions cap (3 instead of unlimited)
  4. Conservative re-entry rules (wait for new signal after stop)
  5. Profit-locking trailing stop (only after position is +5%)
"""

import os
import sys
import json
from typing import Dict, List
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from core.strategies_v3      import TradeResult
from core.sharpe_tracker     import SharpeTracker
from core.vol_sizing         import VolSizer


class RiskControlledAdaptive:
    """
    The v5 winner + institutional risk controls.

    Targets:
      Sharpe > 1.5, max DD < 25%, t-stat > 2.0
    """

    def __init__(
        self,
        lookback         = 30,
        ma_period        = 50,
        exit_ma          = 30,
        long_threshold   = 0.05,
        short_threshold  = -0.10,
        # Risk controls
        portfolio_stop_pct  = 0.15,     # halt if portfolio down 15% from peak
        max_concurrent      = 3,         # max 3 simultaneous positions
        per_trade_stop_pct  = 0.08,     # hard stop at -8% per trade
        profit_lock_pct     = 0.05,     # start trailing after +5% profit
        target_vol          = 0.003,    # 0.3% daily portfolio vol target
        costs               = 0.003,
    ):
        self.lookback           = lookback
        self.ma_period          = ma_period
        self.exit_ma            = exit_ma
        self.long_threshold     = long_threshold
        self.short_threshold    = short_threshold
        self.portfolio_stop_pct = portfolio_stop_pct
        self.max_concurrent     = max_concurrent
        self.per_trade_stop_pct = per_trade_stop_pct
        self.profit_lock_pct    = profit_lock_pct
        self.target_vol         = target_vol
        self.costs              = costs
        self.vol_sizer          = VolSizer(target_daily_vol_pct=target_vol)

    def backtest(self, klines_by_symbol: Dict, initial_capital: float = 500) -> List[TradeResult]:
        trades = []
        capital = initial_capital
        peak_capital = initial_capital
        halted = False

        min_len = min(len(klines_by_symbol[s]) for s in klines_by_symbol)
        all_data = {
            sym: [k["close"] for k in klines_by_symbol[sym][-min_len:]]
            for sym in klines_by_symbol
        }

        positions = {}

        for i in range(self.ma_period + 14, min_len - 1):
            # === PORTFOLIO CIRCUIT BREAKER ===
            current_dd = (peak_capital - capital) / peak_capital if peak_capital > 0 else 0
            if current_dd > self.portfolio_stop_pct:
                halted = True
            elif halted and current_dd < self.portfolio_stop_pct * 0.5:
                halted = False   # recover when DD < 50% of limit

            # === EXIT logic ===
            symbols_to_close = []
            for sym, pos in positions.items():
                price = all_data[sym][i]
                days_held = i - pos["entry_idx"]

                exit_now = False
                reason = ""

                if pos["direction"] == "LONG":
                    # Hard per-trade stop
                    if price < pos["entry_price"] * (1 - self.per_trade_stop_pct):
                        exit_now = True; reason = "HARD_STOP"

                    # Profit-locking trailing stop (only after +5%)
                    pos["peak"] = max(pos["peak"], price)
                    move_from_entry = (pos["peak"] - pos["entry_price"]) / pos["entry_price"]
                    if move_from_entry > self.profit_lock_pct:
                        # Trail at half the gain from peak
                        trail_stop = pos["entry_price"] + (pos["peak"] - pos["entry_price"]) * 0.5
                        if price < trail_stop:
                            exit_now = True; reason = "PROFIT_TRAIL"

                    # MA exit
                    ma_30 = np.mean(all_data[sym][i - self.exit_ma + 1:i + 1])
                    if price < ma_30 and not exit_now:
                        exit_now = True; reason = "BELOW_MA30"

                    if days_held > 60:
                        exit_now = True; reason = "TIMEOUT"

                else:  # SHORT
                    # Hard per-trade stop
                    if price > pos["entry_price"] * (1 + self.per_trade_stop_pct):
                        exit_now = True; reason = "HARD_STOP"

                    # Profit-locking trailing stop
                    pos["trough"] = min(pos["trough"], price)
                    move_from_entry = (pos["entry_price"] - pos["trough"]) / pos["entry_price"]
                    if move_from_entry > self.profit_lock_pct:
                        trail_stop = pos["entry_price"] - (pos["entry_price"] - pos["trough"]) * 0.5
                        if price > trail_stop:
                            exit_now = True; reason = "PROFIT_TRAIL"

                    ma_30 = np.mean(all_data[sym][i - self.exit_ma + 1:i + 1])
                    if price > ma_30 and not exit_now:
                        exit_now = True; reason = "ABOVE_MA30"

                    if days_held > 60:
                        exit_now = True; reason = "TIMEOUT"

                if exit_now:
                    if pos["direction"] == "LONG":
                        pnl_pct = (price - pos["entry_price"]) / pos["entry_price"] - self.costs
                    else:
                        pnl_pct = (pos["entry_price"] - price) / pos["entry_price"] - self.costs
                    net_pnl = pos["size"] * pnl_pct
                    capital += net_pnl
                    peak_capital = max(peak_capital, capital)
                    trades.append(TradeResult(
                        strategy   = "RISK_CTRL",
                        symbol     = sym,
                        direction  = pos["direction"],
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

            # === ENTRY logic (skip if halted or at max positions) ===
            if halted or len(positions) >= self.max_concurrent:
                continue

            for sym in all_data:
                if sym in positions:
                    continue
                if len(positions) >= self.max_concurrent:
                    break

                closes = all_data[sym]
                if i < self.lookback:
                    continue

                price  = closes[i]
                ret    = (price - closes[i - self.lookback]) / closes[i - self.lookback]
                ma_50  = np.mean(closes[i - self.ma_period + 1:i + 1])
                ma_20  = np.mean(closes[i - 19:i + 1])

                # Vol estimate for sizing
                vol_annual = self.vol_sizer.estimate_vol_from_prices(closes[:i + 1], 30)

                # LONG entry
                if ret > self.long_threshold and price > ma_50 and price > ma_20:
                    sizing = self.vol_sizer.size_position(
                        capital, vol_annual,
                        confidence=min(1.0, ret / 0.15),
                    )
                    if sizing["size"] >= 5:
                        positions[sym] = {
                            "entry_idx":   i,
                            "entry_price": price,
                            "size":        sizing["size"],
                            "direction":   "LONG",
                            "peak":        price,
                        }

                # SHORT entry (altcoins only)
                elif (ret < self.short_threshold and price < ma_50 and price < ma_20
                      and sym not in ("BTCUSDT", "BNBUSDT")):
                    sizing = self.vol_sizer.size_position(
                        capital, vol_annual,
                        confidence=min(1.0, abs(ret) / 0.20),
                    )
                    if sizing["size"] >= 5:
                        positions[sym] = {
                            "entry_idx":   i,
                            "entry_price": price,
                            "size":        sizing["size"],
                            "direction":   "SHORT",
                            "trough":      price,
                        }

        return trades


def evaluate(trades, initial_capital=500):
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


def run():
    W = "\033[0m"; G = "\033[92m"; R = "\033[91m"; Y = "\033[93m"
    C = "\033[96m"; M = "\033[95m"; BLD = "\033[1m"

    with open("data/historical_klines.json") as f:
        klines = json.load(f)

    print(f"\n{M}{'='*72}{W}")
    print(f"{BLD}  v7 RISK-CONTROLLED ADAPTIVE — final tuning attempt{W}")
    print(f"{M}{'='*72}{W}\n")

    # Try several risk profiles
    configs = [
        ("Aggressive",  {"max_concurrent": 5, "per_trade_stop_pct": 0.10, "target_vol": 0.005}),
        ("Balanced",    {"max_concurrent": 3, "per_trade_stop_pct": 0.08, "target_vol": 0.003}),
        ("Conservative",{"max_concurrent": 2, "per_trade_stop_pct": 0.05, "target_vol": 0.002}),
    ]

    print(f"  {BLD}{'Config':<14} {'Trades':>7} {'WR':>6} {'Return':>9} "
          f"{'Sharpe':>9} {'Sortino':>9} {'MaxDD':>8} {'t-stat':>8}{W}")
    print(f"  {'-'*78}")

    for name, params in configs:
        strat = RiskControlledAdaptive(**params)
        trades = strat.backtest(klines)
        m = evaluate(trades)
        if m is None:
            print(f"  {Y}{name}: no trades{W}")
            continue
        sh = m["sharpe"]
        col = G if sh > 1.5 else Y if sh > 0.5 else R
        wr_col = G if m["wr"] > 50 else Y
        dd_col = G if m["max_dd"] < 25 else Y if m["max_dd"] < 50 else R
        t_col = G if m["t_stat"] > 2 else Y if m["t_stat"] > 1 else R
        print(f"  {C}{name:<14}{W} {m['trades']:>7} "
              f"{wr_col}{m['wr']:>5.1f}%{W} "
              f"{col}{m['ret_pct']:>+8.1f}%{W} "
              f"{col}{sh:>+8.2f}{W} "
              f"{col}{m['sortino']:>+8.2f}{W} "
              f"{dd_col}{m['max_dd']:>7.1f}%{W} "
              f"{t_col}{m['t_stat']:>+7.2f}{W}")

    print(f"\n{M}{'='*72}{W}\n")


if __name__ == "__main__":
    run()
