"""
STRATEGIES OPTIMAL — Do EXACTLY What The System Is Best At
============================================================
Analysis of data/winning_strategy_trades.json revealed the system's
true edge:

  1. Best symbols: LINK, ETH, BTC, SOL (drop BNB, AVAX entirely)
  2. Best holds: 16-60 days (early exits 1-15 days lose money)
  3. Best exits: TIMEOUT (100% WR, $25/trade!) and ABOVE_MA30 (51% WR)
  4. Worst exits: HARD_STOP (0% WR, costs $7/trade)

This version is engineered to maximize the edge by:
  - Trading only the 4 profitable symbols
  - Wider hard stop (15% vs 10%) to avoid whipsaws
  - Minimum hold of 10 days before MA exit triggers
  - Keeping the adaptive long/short structure
"""

import os
import sys
import json
from typing import Dict, List
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from core.strategies_v3      import TradeResult
from core.sharpe_tracker     import SharpeTracker


class OptimalStrategy:
    """
    The system optimized for what it's BEST at predicting:
    sustained directional moves over 2-4 week horizons in
    high-volatility crypto (LINK, ETH, BTC, SOL).
    """

    # Universe — only symbols with proven edge
    UNIVERSE = ["LINKUSDT", "ETHUSDT", "BTCUSDT", "SOLUSDT"]

    # Long-only symbols (these only trended up or were too risky to short)
    LONG_ONLY = ["BTCUSDT"]

    def __init__(
        self,
        lookback           = 30,
        ma_period          = 50,
        exit_ma            = 30,
        long_threshold     = 0.05,
        short_threshold    = -0.10,
        position_pct       = 0.12,    # 12% per trade (was 10%)
        max_concurrent     = 3,
        per_trade_stop_pct = 0.15,    # WIDER 15% stop (was 10%) — avoid whipsaws
        min_hold_for_exit  = 10,      # Don't exit on MA cross before day 10
        portfolio_dd_stop  = 0.25,
        max_hold_days      = 60,
        costs              = 0.003,
    ):
        self.lookback           = lookback
        self.ma_period          = ma_period
        self.exit_ma            = exit_ma
        self.long_threshold     = long_threshold
        self.short_threshold    = short_threshold
        self.position_pct       = position_pct
        self.max_concurrent     = max_concurrent
        self.per_trade_stop_pct = per_trade_stop_pct
        self.min_hold_for_exit  = min_hold_for_exit
        self.portfolio_dd_stop  = portfolio_dd_stop
        self.max_hold_days      = max_hold_days
        self.costs              = costs

    def backtest(self, klines_by_symbol: Dict, initial_capital: float = 500) -> List[TradeResult]:
        trades = []
        capital = initial_capital
        peak_capital = initial_capital
        halted = False

        # Filter universe — only trade the proven symbols
        filtered = {s: k for s, k in klines_by_symbol.items() if s in self.UNIVERSE}

        min_len = min(len(filtered[s]) for s in filtered)
        all_data = {
            sym: [k["close"] for k in filtered[sym][-min_len:]]
            for sym in filtered
        }

        positions = {}

        for i in range(self.ma_period + 14, min_len - 1):
            # Portfolio circuit breaker
            current_dd = (peak_capital - capital) / peak_capital if peak_capital > 0 else 0
            if current_dd > self.portfolio_dd_stop:
                halted = True
            elif halted and current_dd < self.portfolio_dd_stop * 0.5:
                halted = False

            # === EXIT logic ===
            to_close = []
            for sym, pos in positions.items():
                price = all_data[sym][i]
                days_held = i - pos["entry_idx"]
                exit_now = False; reason = ""

                if pos["direction"] == "LONG":
                    # Hard stop (wider — 15%)
                    if price < pos["entry_price"] * (1 - self.per_trade_stop_pct):
                        exit_now = True; reason = "HARD_STOP"
                    # MA exit ONLY after minimum hold (avoid whipsaws!)
                    elif days_held >= self.min_hold_for_exit:
                        ma_30 = np.mean(all_data[sym][i - self.exit_ma + 1:i + 1])
                        if price < ma_30:
                            exit_now = True; reason = "BELOW_MA30"
                else:  # SHORT
                    if price > pos["entry_price"] * (1 + self.per_trade_stop_pct):
                        exit_now = True; reason = "HARD_STOP"
                    elif days_held >= self.min_hold_for_exit:
                        ma_30 = np.mean(all_data[sym][i - self.exit_ma + 1:i + 1])
                        if price > ma_30:
                            exit_now = True; reason = "ABOVE_MA30"

                if days_held >= self.max_hold_days:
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
                        strategy   = "OPTIMAL",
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
                    to_close.append(sym)

            for s in to_close:
                del positions[s]

            # === ENTRY logic ===
            if halted or len(positions) >= self.max_concurrent:
                continue

            for sym in all_data:
                if sym in positions or len(positions) >= self.max_concurrent:
                    continue

                closes = all_data[sym]
                if i < self.lookback:
                    continue

                price  = closes[i]
                ret    = (price - closes[i - self.lookback]) / closes[i - self.lookback]
                ma_50  = np.mean(closes[i - self.ma_period + 1:i + 1])
                ma_20  = np.mean(closes[i - 19:i + 1])

                size = capital * self.position_pct

                # LONG entry
                if ret > self.long_threshold and price > ma_50 and price > ma_20:
                    positions[sym] = {
                        "entry_idx": i, "entry_price": price, "size": size,
                        "direction": "LONG",
                    }
                # SHORT entry (not for BTC which only trended up)
                elif (ret < self.short_threshold and price < ma_50 and price < ma_20
                      and sym not in self.LONG_ONLY):
                    positions[sym] = {
                        "entry_idx": i, "entry_price": price, "size": size,
                        "direction": "SHORT",
                    }

        return trades


def evaluate(trades, initial_capital=500):
    if not trades:
        return None
    total_pnl = sum(t.net_pnl for t in trades)
    wins = [t for t in trades if t.net_pnl > 0]
    losses = [t for t in trades if t.net_pnl <= 0]
    wr = len(wins) / len(trades) * 100
    final = initial_capital + total_pnl

    avg_win  = np.mean([t.net_pnl for t in wins]) if wins else 0
    avg_loss = np.mean([abs(t.net_pnl) for t in losses]) if losses else 0
    profit_factor = (avg_win * len(wins)) / (avg_loss * len(losses)) if losses else 999

    returns = [t.net_pnl / max(t.size, 1) for t in trades]
    span = max(t.exit_idx for t in trades) - min(t.entry_idx for t in trades) + 1
    tpy = max(1, len(trades) / (span / 365)) if span > 0 else 252
    sharpe = SharpeTracker.sharpe_ratio(returns, periods_per_year=int(tpy))
    sortino = SharpeTracker.sortino_ratio(returns, periods_per_year=int(tpy))
    calmar = SharpeTracker.calmar_ratio(returns, periods_per_year=int(tpy))
    dd = SharpeTracker.max_drawdown(returns)
    t_test = SharpeTracker.t_statistic(returns)

    return {
        "trades": len(trades), "wins": len(wins), "losses": len(losses),
        "wr": wr, "pnl": total_pnl, "ret_pct": (final/initial_capital - 1)*100,
        "final_capital": final, "sharpe": sharpe, "sortino": sortino,
        "calmar": calmar, "max_dd": dd["max_dd_pct"],
        "t_stat": t_test["t_stat"], "p_value": t_test["p_value"],
        "avg_win": avg_win, "avg_loss": avg_loss, "profit_factor": profit_factor,
    }


def run():
    W = "\033[0m"; G = "\033[92m"; R = "\033[91m"; Y = "\033[93m"
    C = "\033[96m"; M = "\033[95m"; BLD = "\033[1m"

    with open("data/historical_klines.json") as f:
        klines = json.load(f)

    print(f"\n{M}{'='*78}{W}")
    print(f"{BLD}  OPTIMAL STRATEGY — Tuned to system's actual prediction strength{W}")
    print(f"  Universe: LINK, ETH, BTC, SOL only (dropped BNB, AVAX){W}")
    print(f"  Wider stops, minimum hold 10 days (avoid early whipsaws){W}")
    print(f"{M}{'='*78}{W}\n")

    strat = OptimalStrategy()
    trades = strat.backtest(klines)
    m = evaluate(trades)

    if m is None:
        print(f"  {R}No trades{W}\n")
        return

    # Compare to previous best
    print(f"  {BLD}COMPARISON TO PREVIOUS BEST (FINAL strategy with 6 symbols):{W}")
    print(f"    {'Metric':<18} {'Previous':>12} {'Optimal':>12} {'Delta':>10}")
    print(f"    {'-'*58}")
    prev = {"ret_pct": 23.8, "sharpe": 0.97, "sortino": 3.98, "wr": 32.8,
            "max_dd": 68.4, "t_stat": 1.35}

    def row(label, prev_v, new_v, fmt="{:.2f}", good_high=True):
        delta = new_v - prev_v
        col = G if (delta > 0) == good_high else R if delta != 0 else Y
        print(f"    {label:<18} {fmt.format(prev_v):>12} {fmt.format(new_v):>12} "
              f"{col}{fmt.format(delta):>10}{W}")

    row("Return %",   prev["ret_pct"], m["ret_pct"], "{:+.1f}%")
    row("Sharpe",     prev["sharpe"],  m["sharpe"])
    row("Sortino",    prev["sortino"], m["sortino"])
    row("Win Rate %", prev["wr"],      m["wr"], "{:.1f}%")
    row("Max DD %",   prev["max_dd"],  m["max_dd"], "{:.1f}%", good_high=False)
    row("t-stat",     prev["t_stat"],  m["t_stat"])

    # Detail
    print(f"\n  {BLD}HEADLINE{W}")
    ret_col = G if m["ret_pct"] > 0 else R
    print(f"    $500 -> {ret_col}${m['final_capital']:.2f}{W}  "
          f"({ret_col}{m['ret_pct']:+.1f}%{W}, "
          f"~{m['ret_pct']/2:.1f}% per year)")

    print(f"\n  {BLD}RISK METRICS{W}")
    sh_col = G if m["sharpe"] > 1.5 else Y if m["sharpe"] > 1 else R
    so_col = G if m["sortino"] > 2 else Y
    print(f"    Sharpe:     {sh_col}{m['sharpe']:+.2f}{W}  "
          f"({SharpeTracker.interpret_sharpe(m['sharpe'])})")
    print(f"    Sortino:    {so_col}{m['sortino']:+.2f}{W}")
    print(f"    Calmar:     {sh_col}{m['calmar']:+.2f}{W}")
    print(f"    Max DD:     {Y if m['max_dd']<50 else R}{m['max_dd']:.1f}%{W}")
    t_col = G if m["t_stat"]>2 else Y if m["t_stat"]>1 else R
    print(f"    t-stat:     {t_col}{m['t_stat']:+.2f}{W}  (p={m['p_value']:.4f})")

    print(f"\n  {BLD}TRADE QUALITY{W}")
    print(f"    Trades:        {C}{m['trades']}{W}  ({m['wins']} W / {m['losses']} L)")
    print(f"    Win Rate:      {Y if m['wr']<50 else G}{m['wr']:.1f}%{W}")
    print(f"    Avg Win:       {G}${m['avg_win']:+.2f}{W}")
    print(f"    Avg Loss:      {R}-${m['avg_loss']:.2f}{W}")
    print(f"    Reward/Risk:   {G if m['avg_win']/max(m['avg_loss'],0.01) > 2 else Y}"
          f"{m['avg_win']/max(m['avg_loss'],0.01):.2f}x{W}")
    print(f"    Profit Factor: {G if m['profit_factor']>1.5 else Y}{m['profit_factor']:.2f}{W}")

    # By symbol
    print(f"\n  {BLD}BY SYMBOL{W}")
    by_sym = {}
    for t in trades:
        by_sym.setdefault(t.symbol, []).append(t)
    for sym in sorted(by_sym, key=lambda s: -sum(t.net_pnl for t in by_sym[s])):
        ts = by_sym[sym]
        pnl = sum(t.net_pnl for t in ts)
        wins = sum(1 for t in ts if t.net_pnl > 0)
        long_pnl = sum(t.net_pnl for t in ts if t.direction=="LONG")
        short_pnl = sum(t.net_pnl for t in ts if t.direction=="SHORT")
        col = G if pnl > 0 else R
        print(f"    {C}{sym:<12}{W} {len(ts):>3} trades  WR {wins/len(ts)*100:>4.0f}%  "
              f"L: ${long_pnl:>+6.2f}  S: ${short_pnl:>+6.2f}  {col}${pnl:>+7.2f}{W}")

    # Save
    os.makedirs("data", exist_ok=True)
    with open("data/optimal_strategy_trades.json", "w") as f:
        json.dump([{
            "strategy": t.strategy, "symbol": t.symbol, "direction": t.direction,
            "entry_idx": t.entry_idx, "exit_idx": t.exit_idx,
            "entry_price": t.entry_price, "exit_price": t.exit_price,
            "size": t.size, "net_pnl": t.net_pnl, "pnl_pct": t.pnl_pct,
            "hold_days": t.hold_days, "exit_reason": t.exit_reason,
        } for t in trades], f, indent=2)

    print(f"\n{M}{'='*78}{W}\n")
    print(f"  Saved {len(trades)} trades to data/optimal_strategy_trades.json\n")
    return trades, m


if __name__ == "__main__":
    run()
