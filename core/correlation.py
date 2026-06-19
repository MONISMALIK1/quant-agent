"""
LAYER 8 — CORRELATION MONITOR
==============================
Two 'diversified' positions that are 0.95 correlated = ONE big bet.
This module computes effective independent positions and prevents
concentration.

Effective N = (sum of eigenvalues)^2 / sum of (eigenvalues^2)
            = how many "real" independent bets you actually have

If you have 4 crypto positions but effective_n = 1.3, you're overexposed.

Usage:
    from core.correlation import CorrelationMonitor
    cm = CorrelationMonitor()
    cm.add_returns("BTCUSDT", btc_returns)
    cm.add_returns("ETHUSDT", eth_returns)
    risk = cm.portfolio_concentration(["BTCUSDT", "ETHUSDT"])
"""

import os
import sys
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


class CorrelationMonitor:
    """Tracks return correlations between assets."""

    def __init__(self, lookback_days: int = 60, max_effective_concentration: float = 2.5):
        self.lookback = lookback_days
        self.max_concentration = max_effective_concentration
        self.returns_by_symbol: Dict[str, List[float]] = {}

    def add_returns(self, symbol: str, returns: List[float]):
        """Store recent log returns for a symbol."""
        self.returns_by_symbol[symbol] = returns[-self.lookback:]

    def correlation_matrix(self, symbols: List[str]) -> Optional[np.ndarray]:
        """Build correlation matrix from stored returns."""
        if len(symbols) < 2:
            return None

        # Find common length
        series = []
        for s in symbols:
            r = self.returns_by_symbol.get(s)
            if r is None or len(r) < 20:
                return None
            series.append(r)

        min_len = min(len(r) for r in series)
        if min_len < 20:
            return None

        aligned = np.array([r[-min_len:] for r in series])
        return np.corrcoef(aligned)

    def effective_n(self, symbols: List[str]) -> Dict:
        """
        Effective number of independent positions.
          1.0 = all same bet
          N   = perfectly diversified

        Method: ratio of squared sum of eigenvalues to sum of squared eigenvalues.
        Comes from random matrix theory / portfolio entropy.
        """
        corr = self.correlation_matrix(symbols)
        if corr is None:
            return {"effective_n": len(symbols), "concentration": 1.0,
                    "verdict": "INSUFFICIENT_DATA"}

        eigenvalues = np.linalg.eigvalsh(corr)
        eigenvalues = np.maximum(eigenvalues, 0)   # numerical safety

        sum_e   = eigenvalues.sum()
        sum_e_sq = (eigenvalues ** 2).sum()
        eff_n = (sum_e ** 2) / sum_e_sq if sum_e_sq > 0 else len(symbols)

        # Concentration = nominal positions / effective positions
        concentration = len(symbols) / eff_n if eff_n > 0 else 1.0

        verdict = "DIVERSIFIED"
        if concentration > 3.0:
            verdict = "SEVERELY CONCENTRATED"
        elif concentration > self.max_concentration:
            verdict = "CONCENTRATED — refuse new same-cluster positions"
        elif concentration > 1.5:
            verdict = "MODERATE CONCENTRATION"

        return {
            "nominal_n":      len(symbols),
            "effective_n":    round(float(eff_n), 2),
            "concentration":  round(float(concentration), 2),
            "avg_correlation":round(float(corr[np.triu_indices_from(corr, k=1)].mean()), 3),
            "max_correlation":round(float(corr[np.triu_indices_from(corr, k=1)].max()), 3),
            "verdict":        verdict,
        }

    def should_accept_position(self, current_symbols: List[str], new_symbol: str) -> tuple:
        """
        Gate: should we accept a new position given current exposure?
        Returns (bool, reason).
        """
        if not current_symbols:
            return True, "first position"

        # Check what effective_n would be WITH the new position
        future = current_symbols + [new_symbol]
        result = self.effective_n(future)

        if result.get("verdict") == "INSUFFICIENT_DATA":
            return True, "no correlation data — accepting"

        if result["concentration"] > self.max_concentration:
            return False, (f"would push concentration to {result['concentration']:.2f}x "
                          f"(limit {self.max_concentration})")

        return True, f"new concentration: {result['concentration']:.2f}x"


if __name__ == "__main__":
    # Test against real crypto data
    import json
    with open("data/historical_klines.json") as f:
        data = json.load(f)

    cm = CorrelationMonitor(lookback_days=60)

    for sym, klines in data.items():
        closes = [k["close"] for k in klines]
        log_returns = np.diff(np.log(closes)).tolist()
        cm.add_returns(sym, log_returns)

    print(f"\n  CORRELATION MATRIX (last 60 days)\n")
    symbols = list(data.keys())
    corr = cm.correlation_matrix(symbols)
    print("           " + " ".join(f"{s[:3]:>7}" for s in symbols))
    for i, s in enumerate(symbols):
        row = f"  {s[:3]:<6}  "
        for j in range(len(symbols)):
            row += f" {corr[i,j]:>6.2f}"
        print(row)

    print(f"\n  CONCENTRATION ANALYSIS:")
    for sample in [["BTCUSDT", "ETHUSDT"],
                   ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
                   list(data.keys())]:
        r = cm.effective_n(sample)
        print(f"    {len(sample)} positions ({', '.join(s[:3] for s in sample)}):  "
              f"effective_n = {r['effective_n']}, "
              f"concentration = {r['concentration']}x  -> {r['verdict']}")
