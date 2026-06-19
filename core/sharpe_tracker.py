"""
SHARPE TRACKER — Risk-Adjusted Performance Metrics
====================================================
Replaces raw P&L thinking with the institutional standard:
  Sharpe, Sortino, Calmar, t-statistic, rolling stability.

A 100% return with 80% drawdown is WORSE than a 20% return with 4% drawdown.
This module forces you to think in those terms.

Usage:
    from core.sharpe_tracker import SharpeTracker
    s = SharpeTracker()
    report = s.full_report()
    s.print_report()

Interpretation thresholds (annualized Sharpe):
    < 0.0    Losing money (worse than cash)
    0.0-1.0  Amateur / retail
    1.0-2.0  Solid systematic — minimum institutional grade
    2.0-3.0  Very good professional
    3.0+     Elite (Citadel/Two Sigma territory)
    5.0+     Renaissance Medallion (alien territory)
"""

import os
import sys
import sqlite3
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

try:
    from scipy import stats
    _SCIPY = True
except ImportError:
    _SCIPY = False


# Institutional constants
RISK_FREE_RATE        = 0.04      # 4% annual T-bill (approx)
TRADING_DAYS_PER_YEAR = 252
SHARPE_ELITE          = 3.0
SHARPE_GOOD           = 2.0
SHARPE_INSTITUTIONAL  = 1.0


class SharpeTracker:
    """
    Computes risk-adjusted metrics from trade history.
    Pulls from the SQLite trades table — no separate persistence.
    """

    DB_PATH = "quant_agent.db"

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or self.DB_PATH

    # -------------------------------------------------------------------
    # CORE METRICS
    # -------------------------------------------------------------------

    @staticmethod
    def sharpe_ratio(returns: List[float], rf_rate: float = RISK_FREE_RATE,
                     periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
        """
        Annualized Sharpe ratio.

        Sharpe = (mean(excess_return) / std(excess_return)) * sqrt(periods_per_year)

        Excess return = return - daily risk-free rate.
        Higher is better. Above 1 means you're being paid for the risk you take.
        """
        if len(returns) < 2:
            return 0.0

        r = np.array(returns, dtype=float)
        rf_per_period = rf_rate / periods_per_year
        excess = r - rf_per_period

        if excess.std() == 0:
            return 0.0
        return float((excess.mean() / excess.std()) * np.sqrt(periods_per_year))

    @staticmethod
    def sortino_ratio(returns: List[float], rf_rate: float = RISK_FREE_RATE,
                      periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
        """
        Like Sharpe but only penalizes downside volatility.
        A strategy can have huge upside swings without being punished here.
        Most professionals prefer Sortino to Sharpe.
        """
        if len(returns) < 2:
            return 0.0

        r = np.array(returns, dtype=float)
        rf_per_period = rf_rate / periods_per_year
        excess = r - rf_per_period
        downside = excess[excess < 0]

        if len(downside) == 0:
            return 999.0   # No losing periods — too good to be true
        if downside.std() == 0:
            return 0.0
        return float((excess.mean() / downside.std()) * np.sqrt(periods_per_year))

    @staticmethod
    def calmar_ratio(returns: List[float],
                     periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
        """
        Annualized return / maximum drawdown.
        Calmar > 1 means recovery time is faster than the loss.
        Best when you care about drawdown psychology, not just return.
        """
        if len(returns) < 2:
            return 0.0

        r = np.array(returns, dtype=float)
        annual_return = r.mean() * periods_per_year

        # Build equity curve
        equity = np.cumprod(1 + r)
        peak   = np.maximum.accumulate(equity)
        dd     = (peak - equity) / peak
        max_dd = dd.max() if len(dd) > 0 else 0

        if max_dd == 0:
            return 999.0
        return float(annual_return / max_dd)

    @staticmethod
    def t_statistic(returns: List[float]) -> Dict:
        """
        Hypothesis test: is the mean return statistically different from zero?

        H0: mean return = 0 (no edge — random)
        H1: mean return > 0 (real edge)

        Reject H0 if p < 0.05. T-stat > 2 = statistically significant.
        Renaissance demanded t-stat > 3 before deploying anything.
        """
        if len(returns) < 5 or not _SCIPY:
            return {"t_stat": 0, "p_value": 1.0, "significant": False,
                    "verdict": "INSUFFICIENT DATA"}

        r = np.array(returns, dtype=float)
        t_stat, p_value = stats.ttest_1samp(r, 0)

        verdict = "RANDOM NOISE"
        if t_stat > 3.0 and p_value < 0.01:
            verdict = "STRONG EDGE — DEPLOY"
        elif t_stat > 2.0 and p_value < 0.05:
            verdict = "REAL EDGE — VIABLE"
        elif t_stat > 1.0:
            verdict = "WEAK EDGE — KEEP TESTING"

        return {
            "t_stat":      float(t_stat),
            "p_value":     float(p_value),
            "significant": bool(p_value < 0.05 and t_stat > 0),
            "verdict":     verdict,
        }

    @staticmethod
    def rolling_sharpe(returns: List[float], window: int = 30,
                       rf_rate: float = RISK_FREE_RATE,
                       periods_per_year: int = TRADING_DAYS_PER_YEAR) -> List[float]:
        """
        Sharpe computed on a rolling window.
        Lets you see if your edge is improving or decaying over time.
        """
        if len(returns) < window:
            return []

        sharpes = []
        for i in range(window, len(returns) + 1):
            window_returns = returns[i-window:i]
            sharpes.append(
                SharpeTracker.sharpe_ratio(window_returns, rf_rate, periods_per_year)
            )
        return sharpes

    @staticmethod
    def max_drawdown(returns: List[float]) -> Dict:
        """Max drawdown and recovery analysis from a returns series."""
        if len(returns) < 2:
            return {"max_dd": 0, "max_dd_pct": 0, "current_dd": 0}

        r = np.array(returns, dtype=float)
        equity = np.cumprod(1 + r)
        peak   = np.maximum.accumulate(equity)
        dd     = (peak - equity) / peak

        return {
            "max_dd_pct":    float(dd.max() * 100),
            "current_dd_pct": float(dd[-1] * 100),
            "max_dd_idx":    int(dd.argmax()),
            "peak_equity":   float(equity[dd.argmax()] if dd.argmax() > 0 else equity[0]),
        }

    @staticmethod
    def interpret_sharpe(sharpe: float) -> str:
        """Human-readable interpretation of a Sharpe value."""
        if sharpe < 0:
            return "LOSING — worse than holding cash"
        if sharpe < 0.5:
            return "BARELY POSITIVE — not worth the risk"
        if sharpe < 1.0:
            return "AMATEUR — below institutional minimum"
        if sharpe < 2.0:
            return "INSTITUTIONAL GRADE — solid systematic trader"
        if sharpe < 3.0:
            return "VERY GOOD — professional quant fund level"
        if sharpe < 5.0:
            return "ELITE — Citadel / Two Sigma territory"
        return "RENAISSANCE — verify you didn't bug the math"

    # -------------------------------------------------------------------
    # DATA EXTRACTION
    # -------------------------------------------------------------------

    def daily_returns(self) -> List[float]:
        """
        Aggregate trades by day, compute daily portfolio return.
        Each day's return = (end_capital - start_capital) / start_capital
        """
        if not os.path.exists(self.db_path):
            return []

        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("""
            SELECT DATE(close_time) AS d,
                   SUM(net_pnl)     AS pnl,
                   MIN(capital_before) AS start_cap,
                   MAX(capital_after)  AS end_cap
            FROM trades
            WHERE status='CLOSED' AND close_time IS NOT NULL
            GROUP BY d
            ORDER BY d ASC
        """)
        rows = c.fetchall()
        conn.close()

        returns = []
        for d, pnl, start, end in rows:
            if start and start > 0:
                returns.append(pnl / start)
        return returns

    def trade_returns(self) -> List[float]:
        """
        Per-trade returns: net_pnl / capital_before_trade.
        Lets us compute Sharpe even with very few trading days.
        """
        if not os.path.exists(self.db_path):
            return []

        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("""
            SELECT net_pnl, capital_before
            FROM trades
            WHERE status='CLOSED' AND net_pnl IS NOT NULL
              AND capital_before IS NOT NULL AND capital_before > 0
            ORDER BY id ASC
        """)
        rows = c.fetchall()
        conn.close()

        return [pnl / cap for pnl, cap in rows]

    def per_strategy_returns(self) -> Dict[str, List[float]]:
        """Trade-level returns broken down by strategy."""
        if not os.path.exists(self.db_path):
            return {}

        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("""
            SELECT trade_type, net_pnl, capital_before
            FROM trades
            WHERE status='CLOSED' AND net_pnl IS NOT NULL
              AND capital_before IS NOT NULL AND capital_before > 0
        """)
        rows = c.fetchall()
        conn.close()

        by_strat = {}
        for strat, pnl, cap in rows:
            by_strat.setdefault(strat, []).append(pnl / cap)
        return by_strat

    # -------------------------------------------------------------------
    # FULL REPORT
    # -------------------------------------------------------------------

    def full_report(self) -> Dict:
        """
        Comprehensive risk-adjusted metrics across the entire trade history.
        Uses daily returns when 5+ days available, otherwise trade-level.
        """
        daily = self.daily_returns()
        trade = self.trade_returns()

        # Choose granularity automatically.
        # Honest annualization: only use real daily returns when we have 20+ days.
        # Trade-level Sharpe is informative but should NOT be naively annualized
        # because dense test data inflates the result.
        EXPECTED_TRADES_PER_DAY = 4   # realistic production cadence

        if len(daily) >= 20:
            returns = daily
            periods_per_year = TRADING_DAYS_PER_YEAR
            granularity = f"daily ({len(daily)} days) — institutional grade"
            data_quality = "GOOD"
        elif len(daily) >= 5:
            returns = daily
            periods_per_year = TRADING_DAYS_PER_YEAR
            granularity = f"daily ({len(daily)} days) — needs 20+ for high confidence"
            data_quality = "LOW"
        else:
            returns = trade
            # CAP annualization at a realistic 4 trades/day. Otherwise dense
            # backtest data produces Sharpe values that won't survive live.
            periods_per_year = EXPECTED_TRADES_PER_DAY * TRADING_DAYS_PER_YEAR
            granularity = (f"per-trade ({len(trade)} trades) — "
                           f"capped at {EXPECTED_TRADES_PER_DAY} trades/day "
                           f"(< 5 trading days, results are tentative)")
            data_quality = "POOR — Sharpe inflated, gather more days"

        if not returns:
            return {"error": "No closed trades yet"}

        sharpe    = self.sharpe_ratio(returns, periods_per_year=periods_per_year)
        sortino   = self.sortino_ratio(returns, periods_per_year=periods_per_year)
        calmar    = self.calmar_ratio(returns, periods_per_year=periods_per_year)
        t_test    = self.t_statistic(returns)
        dd        = self.max_drawdown(returns)
        rolling   = self.rolling_sharpe(returns, window=min(30, len(returns)//3),
                                        periods_per_year=periods_per_year)

        # Per-strategy breakdown
        strat_metrics = {}
        for strat, strat_returns in self.per_strategy_returns().items():
            if len(strat_returns) >= 5:
                strat_metrics[strat] = {
                    "n":       len(strat_returns),
                    "sharpe":  self.sharpe_ratio(strat_returns, periods_per_year=periods_per_year),
                    "sortino": self.sortino_ratio(strat_returns, periods_per_year=periods_per_year),
                    "t_stat":  self.t_statistic(strat_returns)["t_stat"],
                    "p_value": self.t_statistic(strat_returns)["p_value"],
                }

        return {
            "granularity":        granularity,
            "data_quality":       data_quality,
            "n_observations":     len(returns),
            "sharpe_ratio":       round(sharpe, 3),
            "sortino_ratio":      round(sortino, 3),
            "calmar_ratio":       round(calmar, 3),
            "sharpe_verdict":     self.interpret_sharpe(sharpe),
            "t_statistic":        round(t_test["t_stat"], 3),
            "p_value":            round(t_test["p_value"], 4),
            "edge_significant":   t_test["significant"],
            "edge_verdict":       t_test["verdict"],
            "max_drawdown_pct":   round(dd["max_dd_pct"], 2),
            "rolling_sharpe":     [round(s, 2) for s in rolling[-10:]],
            "rolling_trend":      self._trend_direction(rolling),
            "strategy_breakdown": strat_metrics,
        }

    @staticmethod
    def _trend_direction(rolling: List[float]) -> str:
        """Is the rolling Sharpe trending up, down, or flat?"""
        if len(rolling) < 3:
            return "INSUFFICIENT_DATA"
        recent = rolling[-min(10, len(rolling)):]
        if not _SCIPY:
            return "TRENDING_UP" if recent[-1] > recent[0] else "TRENDING_DOWN"
        slope, _, _, p_value, _ = stats.linregress(range(len(recent)), recent)
        if p_value > 0.10:
            return "FLAT (no significant trend)"
        return "IMPROVING" if slope > 0 else "DECAYING (warning)"

    # -------------------------------------------------------------------
    # PRETTY PRINT
    # -------------------------------------------------------------------

    def print_report(self):
        """Print the institutional-grade report."""
        r = self.full_report()

        if "error" in r:
            print(f"\n  [WARN] {r['error']}\n")
            return

        # Color codes
        W = "\033[0m"; G = "\033[92m"; R = "\033[91m"
        Y = "\033[93m"; C = "\033[96m"; M = "\033[95m"; BLD = "\033[1m"

        def color_sharpe(s):
            if s >= SHARPE_ELITE:         return G
            if s >= SHARPE_GOOD:          return G
            if s >= SHARPE_INSTITUTIONAL: return Y
            if s >= 0:                    return Y
            return R

        sh = r["sharpe_ratio"]
        so = r["sortino_ratio"]
        ca = r["calmar_ratio"]

        print(f"\n{BLD}{M}{'='*70}{W}")
        print(f"{BLD}  RISK-ADJUSTED PERFORMANCE — INSTITUTIONAL METRICS{W}")
        print(f"{M}{'='*70}{W}")
        print(f"  Data:           {C}{r['granularity']}{W}")
        print(f"  Observations:   {C}{r['n_observations']}{W}")
        dq_color = G if r['data_quality'] == "GOOD" else Y if r['data_quality'] == "LOW" else R
        print(f"  Data quality:   {dq_color}{r['data_quality']}{W}")
        print()

        print(f"{BLD}  Core Ratios:{W}")
        print(f"    Sharpe   : {color_sharpe(sh)}{sh:>7.3f}{W}   "
              f"(Sortino: {color_sharpe(so)}{so:>6.2f}{W}, "
              f"Calmar: {color_sharpe(ca)}{ca:>6.2f}{W})")
        print(f"    Verdict  : {color_sharpe(sh)}{r['sharpe_verdict']}{W}")
        print()

        print(f"{BLD}  Statistical Significance (is the edge real?):{W}")
        t_color = G if r["edge_significant"] else R
        print(f"    t-statistic : {t_color}{r['t_statistic']:>6.2f}{W}  "
              f"(need > 2 for 95% confidence)")
        print(f"    p-value     : {t_color}{r['p_value']:>6.4f}{W}  "
              f"(need < 0.05)")
        print(f"    Verdict     : {t_color}{r['edge_verdict']}{W}")
        print()

        print(f"{BLD}  Drawdown:{W}")
        dd_color = G if r["max_drawdown_pct"] < 8 else R
        print(f"    Max DD      : {dd_color}{r['max_drawdown_pct']:.2f}%{W}  "
              f"(institutional limit: 8%)")
        print()

        if r["rolling_sharpe"]:
            print(f"{BLD}  Rolling Sharpe (last 10 windows):{W}")
            line = "    "
            for s in r["rolling_sharpe"]:
                col = color_sharpe(s)
                line += f"{col}{s:>5.2f}{W} "
            print(line)
            trend_color = G if "IMPROVING" in r["rolling_trend"] else R if "DECAY" in r["rolling_trend"] else Y
            print(f"    Trend       : {trend_color}{r['rolling_trend']}{W}")
            print()

        if r["strategy_breakdown"]:
            print(f"{BLD}  Per-Strategy Risk-Adjusted Returns:{W}")
            print(f"    {'Strategy':<18} {'N':>4}  {'Sharpe':>8}  {'Sortino':>8}  {'t-stat':>7}  {'p-value':>8}")
            print(f"    {'-'*65}")
            for strat, m in r["strategy_breakdown"].items():
                col = color_sharpe(m["sharpe"])
                print(f"    {C}{strat:<18}{W} {m['n']:>4}  "
                      f"{col}{m['sharpe']:>8.2f}{W}  "
                      f"{col}{m['sortino']:>8.2f}{W}  "
                      f"{col}{m['t_stat']:>7.2f}{W}  "
                      f"{m['p_value']:>8.4f}")
            print()

        print(f"{M}{'='*70}{W}")
        print(f"{Y}  Reference: Sharpe < 1 amateur | 1-2 institutional | 2-3 pro | 3+ elite{W}")
        print(f"{M}{'='*70}{W}\n")


if __name__ == "__main__":
    SharpeTracker().print_report()
