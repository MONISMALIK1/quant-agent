"""
SENSITIVITY TEST
=================
How robust are the layers to parameter changes?
Runs the same backtest sweeping one parameter at a time and reports
how the Sharpe / drawdown / win rate change.

This is how Renaissance validates that a parameter choice isn't
overfit -- if small changes cause big swings, the result is fragile.

Usage:
    python3 sensitivity_test.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from core.backtest_v2 import BacktestV2
from core.sharpe_tracker import SharpeTracker

W = "\033[0m"; G = "\033[92m"; R = "\033[91m"
Y = "\033[93m"; C = "\033[96m"; BLD = "\033[1m"


def quick_backtest(target_vol=0.003, max_pos=0.08, min_confidence=0.45,
                   regime_threshold=0.30):
    """Run backtest with custom params, return key metrics."""
    bt = BacktestV2(use_layers=True)
    bt.vol_sizer.target_daily_vol = target_vol
    bt.vol_sizer.max_position_pct = max_pos
    # Note: would need to expose these in BacktestV2 to fully sweep
    bt.run()

    if not bt.trades:
        return {"trades": 0, "pnl": 0, "sharpe": 0, "dd": 0, "wr": 0}

    returns = [t["net_pnl"]/t["capital_before"] for t in bt.trades
               if t["capital_before"] > 0]
    years = bt.days / 365
    tpy = max(1, len(returns) / years)

    return {
        "trades":  len(bt.trades),
        "pnl":     bt.capital - 500,
        "sharpe":  SharpeTracker.sharpe_ratio(returns, periods_per_year=int(tpy)),
        "dd":      SharpeTracker.max_drawdown(returns)["max_dd_pct"],
        "wr":      sum(1 for t in bt.trades if t["net_pnl"] > 0) / len(bt.trades) * 100,
    }


def sweep_target_vol():
    print(f"\n{BLD}TARGET DAILY VOL SWEEP{W}")
    print(f"  {'target_vol':<14} {'trades':>8} {'WR':>8} {'PnL':>10} {'Sharpe':>9} {'MaxDD':>9}")
    print(f"  {'-'*60}")
    for tv in [0.001, 0.002, 0.003, 0.005, 0.008]:
        r = quick_backtest(target_vol=tv)
        col = G if r['sharpe'] > 0 else R
        print(f"  {tv:<14.4f} {r['trades']:>8} {r['wr']:>7.1f}% "
              f"${r['pnl']:>+8.2f} {col}{r['sharpe']:>+8.2f}{W} {r['dd']:>8.1f}%")


def sweep_max_position():
    print(f"\n{BLD}MAX POSITION % SWEEP{W}")
    print(f"  {'max_pos':<10} {'trades':>8} {'WR':>8} {'PnL':>10} {'Sharpe':>9} {'MaxDD':>9}")
    print(f"  {'-'*55}")
    for mp in [0.04, 0.06, 0.08, 0.10, 0.15]:
        r = quick_backtest(max_pos=mp)
        col = G if r['sharpe'] > 0 else R
        print(f"  {mp:<10.2f} {r['trades']:>8} {r['wr']:>7.1f}% "
              f"${r['pnl']:>+8.2f} {col}{r['sharpe']:>+8.2f}{W} {r['dd']:>8.1f}%")


if __name__ == "__main__":
    print(f"\n{C}{'='*70}{W}")
    print(f"{BLD}  SENSITIVITY TEST — does the layered system depend on lucky params?{W}")
    print(f"{C}{'='*70}{W}")

    sweep_target_vol()
    sweep_max_position()

    print(f"\n{Y}INTERPRETATION:{W}")
    print(f"  - If Sharpe varies wildly across rows -> system is FRAGILE/overfit")
    print(f"  - If Sharpe is steady -> system is ROBUST")
    print(f"  - If all rows are negative -> the strategy itself has no edge\n")
