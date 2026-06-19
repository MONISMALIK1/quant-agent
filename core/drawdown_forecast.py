"""
LAYER 6 — MONTE CARLO DRAWDOWN FORECASTER
==========================================
Before deploying capital, simulate 10,000 possible futures with your
strategy's win rate / avg win / avg loss.  Get the distribution of
maximum drawdowns you should expect.

This tells you:
  - "95% of the time, max DD will be < X%"
  - "Worst case: max DD could hit Y%"
  - "Time to recovery after a typical drawdown: Z trades"

If your risk limit is 8% but the simulation says 95% chance you'll see
12% — your sizing is too aggressive. Adjust BEFORE going live.

Usage:
    from core.drawdown_forecast import forecast_drawdown
    r = forecast_drawdown(win_rate=0.55, avg_win=0.025, avg_loss=0.020, n_trades=500)
    r['p95_max_dd']  # expected worst drawdown 95% of the time
"""

import os
import sys
import random
from typing import Dict, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def forecast_drawdown(
    win_rate:  float,
    avg_win:   float,
    avg_loss:  float,
    n_trades:  int   = 500,
    n_sims:    int   = 10000,
    seed:      Optional[int] = 42,
) -> Dict:
    """
    Monte Carlo simulate the strategy's drawdown distribution.

    Args:
        win_rate:  probability of winning (0-1)
        avg_win:   average winning trade return as % (e.g. 0.025 = +2.5%)
        avg_loss:  average losing trade return as % (positive number, e.g. 0.02 = -2%)
        n_trades:  number of trades in each simulated path
        n_sims:    number of simulated paths

    Returns:
        Dict with distribution statistics
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    max_dds = []
    final_capitals = []
    times_to_recovery = []

    for _ in range(n_sims):
        equity = 1.0
        peak   = 1.0
        max_dd = 0.0
        last_peak_idx = 0
        recovery_times = []

        for i in range(n_trades):
            if random.random() < win_rate:
                equity *= (1 + avg_win)
            else:
                equity *= (1 - avg_loss)

            if equity > peak:
                if peak > 0 and last_peak_idx > 0:
                    recovery_times.append(i - last_peak_idx)
                peak = equity
                last_peak_idx = i

            dd = (peak - equity) / peak if peak > 0 else 0
            if dd > max_dd:
                max_dd = dd

        max_dds.append(max_dd)
        final_capitals.append(equity)
        if recovery_times:
            times_to_recovery.append(np.mean(recovery_times))

    max_dds        = np.array(max_dds)
    final_capitals = np.array(final_capitals)

    return {
        "win_rate":        win_rate,
        "avg_win_pct":     round(avg_win * 100, 2),
        "avg_loss_pct":    round(avg_loss * 100, 2),
        "n_trades":        n_trades,
        "n_sims":          n_sims,

        "median_max_dd":   round(float(np.median(max_dds)) * 100, 2),
        "p90_max_dd":      round(float(np.percentile(max_dds, 90)) * 100, 2),
        "p95_max_dd":      round(float(np.percentile(max_dds, 95)) * 100, 2),
        "p99_max_dd":      round(float(np.percentile(max_dds, 99)) * 100, 2),
        "worst_max_dd":    round(float(max_dds.max()) * 100, 2),

        "median_return":   round((float(np.median(final_capitals)) - 1) * 100, 2),
        "p5_return":       round((float(np.percentile(final_capitals, 5)) - 1) * 100, 2),
        "p95_return":      round((float(np.percentile(final_capitals, 95)) - 1) * 100, 2),

        "ruin_probability":float(np.mean(max_dds > 0.50)),
        "avg_recovery_trades": round(float(np.mean(times_to_recovery)), 1) if times_to_recovery else 0,
    }


def print_forecast(r: Dict, your_limit: float = 0.08):
    """Pretty-print the forecast with risk assessment."""
    W = "\033[0m"; G = "\033[92m"; R = "\033[91m"
    Y = "\033[93m"; C = "\033[96m"; BLD = "\033[1m"

    print(f"\n{BLD}  DRAWDOWN MONTE CARLO — {r['n_sims']} sims of {r['n_trades']} trades{W}")
    print(f"  WR: {C}{r['win_rate']*100:.1f}%{W}  "
          f"avg_win: {C}+{r['avg_win_pct']:.2f}%{W}  "
          f"avg_loss: {C}-{r['avg_loss_pct']:.2f}%{W}\n")

    def dd_color(dd_pct, limit_pct=your_limit*100):
        if dd_pct <= limit_pct:        return G
        if dd_pct <= limit_pct * 1.5:  return Y
        return R

    p50 = r['median_max_dd']
    p95 = r['p95_max_dd']
    p99 = r['p99_max_dd']

    print(f"  Expected max drawdown:")
    print(f"    Median (50%):  {dd_color(p50)}{p50:>6.2f}%{W}  (typical outcome)")
    print(f"    90th pctile:   {dd_color(r['p90_max_dd'])}{r['p90_max_dd']:>6.2f}%{W}")
    print(f"    95th pctile:   {dd_color(p95)}{p95:>6.2f}%{W}  (plan for this)")
    print(f"    99th pctile:   {dd_color(p99)}{p99:>6.2f}%{W}  (worst case)")
    print(f"    Absolute worst:{dd_color(r['worst_max_dd'])}{r['worst_max_dd']:>6.2f}%{W}")

    print(f"\n  Expected return (over {r['n_trades']} trades):")
    ret_col = G if r['median_return'] > 0 else R
    print(f"    Median:   {ret_col}{r['median_return']:>+6.1f}%{W}")
    print(f"    5th pct:  {R}{r['p5_return']:>+6.1f}%{W}  (bad luck case)")
    print(f"    95th pct: {G}{r['p95_return']:>+6.1f}%{W}  (good luck case)")

    print(f"\n  Risk verdict:")
    if p95 > your_limit * 100 * 1.5:
        print(f"    {R}DANGER — 95% DD ({p95}%) exceeds your limit ({your_limit*100}%) by 50%+{W}")
        print(f"    Recommendation: cut sizing in half OR raise your DD limit\n")
    elif p95 > your_limit * 100:
        print(f"    {Y}WARNING — 95% DD ({p95}%) exceeds your limit ({your_limit*100}%){W}")
        print(f"    You'll hit your circuit breaker ~5% of the time\n")
    else:
        print(f"    {G}SAFE — 95% DD ({p95}%) within your limit ({your_limit*100}%){W}\n")


if __name__ == "__main__":
    # Forecast for current backtest stats (37% WR, ~5% wins, ~5% losses)
    print(f"\n{'='*65}")
    print(f"  CURRENT STRATEGY (37% WR, raw backtest)")
    print(f"{'='*65}")
    r1 = forecast_drawdown(win_rate=0.37, avg_win=0.05, avg_loss=0.05, n_trades=792)
    print_forecast(r1, your_limit=0.08)

    print(f"\n{'='*65}")
    print(f"  TARGET STRATEGY (after filters, hoping for 60% WR)")
    print(f"{'='*65}")
    r2 = forecast_drawdown(win_rate=0.60, avg_win=0.04, avg_loss=0.03, n_trades=500)
    print_forecast(r2, your_limit=0.08)

    print(f"\n{'='*65}")
    print(f"  ELITE TARGET (65% WR, vol-scaled sizing)")
    print(f"{'='*65}")
    r3 = forecast_drawdown(win_rate=0.65, avg_win=0.025, avg_loss=0.018, n_trades=500)
    print_forecast(r3, your_limit=0.08)
