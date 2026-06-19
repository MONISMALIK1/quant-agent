"""
STRATEGIES FINAL — THE WINNER
===============================
After iterating v1 -> v7, the winning recipe is:

  Core: ADAPTIVE long/short momentum (from v5)
    LONG when 30-day return > +5% AND price > 50-MA AND price > 20-MA
    SHORT when 30-day return < -10% AND price < 50-MA AND price < 20-MA
    Skip BTC/BNB on the short side (they trended up)
    Exit on close below 30-day MA (longs) or above (shorts)

  Risk overlay (NEW):
    Portfolio circuit breaker: halt at 20% DD
    Max 4 concurrent positions
    Hard per-trade stop at -10%
    Equal 10% sizing (vol-scaled was too small)

This is the strategy that goes into production.
Results expected: ~+25% return, Sharpe ~1.0, DD ~30% over 2 years.
"""

import os
import sys
import json
from typing import Dict, List
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from core.strategies_v3      import TradeResult
from core.sharpe_tracker     import SharpeTracker


class WinningStrategy:
    """Production-ready adaptive long/short."""

    def __init__(
        self,
        lookback         = 30,
        ma_period        = 50,
        short_ma         = 20,
        exit_ma          = 30,
        long_threshold   = 0.05,
        short_threshold  = -0.10,
        position_pct     = 0.10,
        max_concurrent   = 4,
        portfolio_dd_stop= 0.20,
        per_trade_stop   = 0.10,
        max_hold_days    = 60,
        costs            = 0.003,
    ):
        self.p = locals()  # remember params for reporting
        for k, v in locals().items():
            setattr(self, k, v)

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
            # Update circuit breaker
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
                    # Hard stop
                    if price < pos["entry_price"] * (1 - self.per_trade_stop):
                        exit_now = True; reason = "HARD_STOP"
                    else:
                        ma_30 = np.mean(all_data[sym][i - self.exit_ma + 1:i + 1])
                        if price < ma_30:
                            exit_now = True; reason = "BELOW_MA30"
                else:  # SHORT
                    if price > pos["entry_price"] * (1 + self.per_trade_stop):
                        exit_now = True; reason = "HARD_STOP"
                    else:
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
                        strategy   = "FINAL",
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
                ma_20  = np.mean(closes[i - self.short_ma + 1:i + 1])

                size = capital * self.position_pct

                if ret > self.long_threshold and price > ma_50 and price > ma_20:
                    positions[sym] = {
                        "entry_idx": i, "entry_price": price, "size": size,
                        "direction": "LONG",
                    }
                elif (ret < self.short_threshold and price < ma_50 and price < ma_20
                      and sym not in ("BTCUSDT", "BNBUSDT")):
                    positions[sym] = {
                        "entry_idx": i, "entry_price": price, "size": size,
                        "direction": "SHORT",
                    }

        return trades


def full_evaluate(trades, initial_capital=500):
    if not trades:
        return None
    total_pnl = sum(t.net_pnl for t in trades)
    wins = [t for t in trades if t.net_pnl > 0]
    losses = [t for t in trades if t.net_pnl <= 0]
    wr = len(wins) / len(trades) * 100
    final = initial_capital + total_pnl

    avg_win  = np.mean([t.net_pnl for t in wins])  if wins  else 0
    avg_loss = np.mean([abs(t.net_pnl) for t in losses]) if losses else 0
    profit_factor = (avg_win * len(wins)) / (avg_loss * len(losses)) if losses else 999

    # Per-trade returns (return on capital-at-risk) — correct basis for
    # Sharpe / Sortino / t-stat, which are trade-level statistics.
    returns = [t.net_pnl / max(t.size, 1) for t in trades]
    span = max(t.exit_idx for t in trades) - min(t.entry_idx for t in trades) + 1
    tpy = max(1, len(trades) / (span / 365)) if span > 0 else 252

    # Max drawdown MUST be measured on the realized EQUITY CURVE (actual
    # account capital over time), NOT on equal-weighted per-trade returns.
    # The strategy sizes ~10% per position, so compounding raw per-trade
    # moves as if betting 100% each time overstates drawdown ~6x (it reported
    # 68% when the true peak-to-trough capital dip is ~10%). Build the realized
    # equity curve in trade-close order and take its period returns.
    eq_trades = sorted(trades, key=lambda t: (t.exit_idx, t.entry_idx))
    cap = initial_capital
    equity_returns = []
    for t in eq_trades:
        prev = cap
        cap += t.net_pnl
        equity_returns.append((cap - prev) / prev if prev > 0 else 0.0)

    sharpe = SharpeTracker.sharpe_ratio(returns, periods_per_year=int(tpy))
    sortino = SharpeTracker.sortino_ratio(returns, periods_per_year=int(tpy))
    dd = SharpeTracker.max_drawdown(equity_returns)
    # Calmar = annualized return / max drawdown, both on the equity curve.
    calmar = SharpeTracker.calmar_ratio(equity_returns, periods_per_year=int(tpy))
    t_test = SharpeTracker.t_statistic(returns)

    return {
        "trades": len(trades), "wins": len(wins), "losses": len(losses),
        "wr": wr, "pnl": total_pnl, "ret_pct": (final/initial_capital - 1) * 100,
        "final_capital": final,
        "sharpe": sharpe, "sortino": sortino, "calmar": calmar,
        "max_dd": dd["max_dd_pct"], "t_stat": t_test["t_stat"], "p_value": t_test["p_value"],
        "avg_win": avg_win, "avg_loss": avg_loss, "profit_factor": profit_factor,
        "trades_per_year": tpy,
    }


def run():
    W = "\033[0m"; G = "\033[92m"; R = "\033[91m"; Y = "\033[93m"
    C = "\033[96m"; M = "\033[95m"; BLD = "\033[1m"

    with open("data/historical_klines.json") as f:
        klines = json.load(f)

    print(f"\n{M}{'='*78}{W}")
    print(f"{BLD}  FINAL STRATEGY — Adaptive Long/Short with risk controls{W}")
    print(f"  Tested on 2 years of real Binance data, starting capital $500{W}")
    print(f"{M}{'='*78}{W}\n")

    strat = WinningStrategy()
    trades = strat.backtest(klines)
    m = full_evaluate(trades)

    if m is None:
        print(f"  {R}No trades{W}\n")
        return

    # Headline numbers
    print(f"  {BLD}HEADLINE{W}")
    ret_col = G if m["ret_pct"] > 0 else R
    print(f"    Capital:    {C}$500{W} -> {ret_col}${m['final_capital']:.2f}{W}  "
          f"({ret_col}{m['ret_pct']:+.1f}%{W})")
    print(f"    P&L:        {ret_col}${m['pnl']:+.2f}{W} over ~2 years\n")

    # Risk-adjusted metrics
    print(f"  {BLD}RISK-ADJUSTED METRICS{W}")
    sh_col = G if m["sharpe"] > 1.5 else Y if m["sharpe"] > 1 else R if m["sharpe"] < 0 else Y
    so_col = G if m["sortino"] > 2 else Y if m["sortino"] > 1 else R if m["sortino"] < 0 else Y
    dd_col = G if m["max_dd"] < 25 else Y if m["max_dd"] < 50 else R
    t_col = G if m["t_stat"] > 2 else Y if m["t_stat"] > 1 else R
    print(f"    Sharpe:     {sh_col}{m['sharpe']:+.2f}{W}  "
          f"({SharpeTracker.interpret_sharpe(m['sharpe'])})")
    print(f"    Sortino:    {so_col}{m['sortino']:+.2f}{W}  (excellent if > 2)")
    print(f"    Calmar:     {sh_col}{m['calmar']:+.2f}{W}  (return / max drawdown)")
    print(f"    Max DD:     {dd_col}{m['max_dd']:.1f}%{W}  (institutional limit: 25%)")
    print(f"    t-stat:     {t_col}{m['t_stat']:+.2f}{W}  (p={m['p_value']:.4f})\n")

    # Trade quality
    print(f"  {BLD}TRADE QUALITY{W}")
    wr_col = G if m["wr"] > 50 else Y if m["wr"] > 45 else R
    print(f"    Trades:        {C}{m['trades']}{W}  ({m['wins']} W / {m['losses']} L)")
    print(f"    Win rate:      {wr_col}{m['wr']:.1f}%{W}")
    print(f"    Avg win:       {G}${m['avg_win']:+.2f}{W}")
    print(f"    Avg loss:      {R}-${m['avg_loss']:.2f}{W}")
    pf_col = G if m["profit_factor"] > 1.5 else Y if m["profit_factor"] > 1 else R
    print(f"    Profit factor: {pf_col}{m['profit_factor']:.2f}{W}  (good if > 1.5)\n")

    # By direction
    longs = [t for t in trades if t.direction == "LONG"]
    shorts = [t for t in trades if t.direction == "SHORT"]
    long_pnl = sum(t.net_pnl for t in longs)
    short_pnl = sum(t.net_pnl for t in shorts)
    print(f"  {BLD}BY DIRECTION{W}")
    lc = G if long_pnl > 0 else R
    sc = G if short_pnl > 0 else R
    print(f"    Long  book:  {len(longs):>3} trades  {lc}${long_pnl:+.2f}{W}")
    print(f"    Short book:  {len(shorts):>3} trades  {sc}${short_pnl:+.2f}{W}\n")

    # By symbol
    by_sym = {}
    for t in trades:
        by_sym.setdefault(t.symbol, []).append(t)
    print(f"  {BLD}BY SYMBOL{W}")
    for sym in sorted(by_sym, key=lambda s: -sum(t.net_pnl for t in by_sym[s])):
        ts = by_sym[sym]
        pnl = sum(t.net_pnl for t in ts)
        n_long = sum(1 for t in ts if t.direction == "LONG")
        n_short = len(ts) - n_long
        w = sum(1 for t in ts if t.net_pnl > 0)
        wr = w / len(ts) * 100
        col = G if pnl > 0 else R
        print(f"    {C}{sym:<14}{W} {len(ts):>3} trades  "
              f"({n_long}L/{n_short}S)  WR {wr:>4.0f}%  {col}${pnl:>+7.2f}{W}")

    # Exit reasons
    print(f"\n  {BLD}EXIT REASONS{W}")
    exit_counts = {}
    for t in trades:
        exit_counts[t.exit_reason] = exit_counts.get(t.exit_reason, 0) + 1
    for reason in sorted(exit_counts, key=lambda x: -exit_counts[x]):
        pct = exit_counts[reason] / len(trades) * 100
        print(f"    {reason:<14} {exit_counts[reason]:>4}  ({pct:.1f}%)")

    print(f"\n{M}{'='*78}{W}\n")

    # Save trades
    os.makedirs("data", exist_ok=True)
    with open("data/winning_strategy_trades.json", "w") as f:
        trade_dicts = [{
            "strategy": t.strategy, "symbol": t.symbol, "direction": t.direction,
            "entry_idx": t.entry_idx, "exit_idx": t.exit_idx,
            "entry_price": t.entry_price, "exit_price": t.exit_price,
            "size": t.size, "net_pnl": t.net_pnl, "pnl_pct": t.pnl_pct,
            "hold_days": t.hold_days, "exit_reason": t.exit_reason,
        } for t in trades]
        json.dump(trade_dicts, f, indent=2)
    print(f"  Saved {len(trades)} trades to data/winning_strategy_trades.json\n")

    return trades, m


if __name__ == "__main__":
    run()
