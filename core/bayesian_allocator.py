"""
LAYER 9 — BAYESIAN STRATEGY ALLOCATOR
======================================
Instead of hardcoded 40/40/10/10 capital allocation, let the data decide.

After each trade, update the belief that a strategy is "good" using
a Beta distribution. The strategy that keeps winning gets more capital.
The strategy that keeps losing gets less.

This is meta-learning across strategies — the system self-improves.

Usage:
    from core.bayesian_allocator import BayesianAllocator
    ba = BayesianAllocator(strategies=["MOMENTUM", "MEAN_REVERSION"])
    ba.update("MOMENTUM", won=True, pnl=12.50)
    weight = ba.weight("MOMENTUM")
"""

import os
import sys
from typing import Dict, List
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


class BayesianAllocator:
    """
    Beta-distribution allocator with PnL weighting.
    """

    PRIOR_WINS   = 5    # starts at 50% belief (5 wins, 5 losses)
    PRIOR_LOSSES = 5
    DECAY_FACTOR = 0.99  # older trades count less

    def __init__(self, strategies: List[str], prior_strength: int = 5):
        self.strategies = strategies
        self.PRIOR_WINS   = prior_strength
        self.PRIOR_LOSSES = prior_strength

        self.posteriors: Dict[str, Dict] = {
            s: {
                "wins":     self.PRIOR_WINS,
                "losses":   self.PRIOR_LOSSES,
                "total_pnl": 0.0,
                "n_trades":  0,
            }
            for s in strategies
        }

    # -------------------------------------------------------------------
    # ONLINE UPDATE
    # -------------------------------------------------------------------

    def update(self, strategy: str, won: bool, pnl: float = 0):
        """Update posterior after a closed trade."""
        if strategy not in self.posteriors:
            self.posteriors[strategy] = {
                "wins":      self.PRIOR_WINS,
                "losses":    self.PRIOR_LOSSES,
                "total_pnl": 0.0,
                "n_trades":  0,
            }

        # Apply decay to all strategies (older trades matter less)
        for s in self.posteriors:
            self.posteriors[s]["wins"]   *= self.DECAY_FACTOR
            self.posteriors[s]["losses"] *= self.DECAY_FACTOR

        # Record this trade
        if won:
            self.posteriors[strategy]["wins"] += 1
        else:
            self.posteriors[strategy]["losses"] += 1

        self.posteriors[strategy]["total_pnl"] += pnl
        self.posteriors[strategy]["n_trades"]  += 1

    # -------------------------------------------------------------------
    # POSTERIOR QUERIES
    # -------------------------------------------------------------------

    def posterior_mean(self, strategy: str) -> float:
        """Estimated win probability = wins / (wins + losses)."""
        p = self.posteriors.get(strategy)
        if not p:
            return 0.5
        return p["wins"] / (p["wins"] + p["losses"])

    def posterior_variance(self, strategy: str) -> float:
        """Uncertainty in our estimate."""
        p = self.posteriors.get(strategy)
        if not p:
            return 1.0
        a, b = p["wins"], p["losses"]
        return (a * b) / ((a + b)**2 * (a + b + 1))

    def thompson_sample(self, strategy: str) -> float:
        """
        Thompson sampling: draw from Beta(wins, losses).
        Used for exploration — sometimes pick the strategy you're uncertain about.
        """
        p = self.posteriors.get(strategy)
        if not p:
            return 0.5
        return float(np.random.beta(p["wins"], p["losses"]))

    def weights(self, use_thompson: bool = False, use_pnl: bool = True) -> Dict[str, float]:
        """
        Capital allocation across strategies.

        Options:
            use_thompson: sample from posteriors (more exploration)
            use_pnl:      weight by realized PnL too, not just win rate
        """
        scores = {}
        for s in self.strategies:
            if use_thompson:
                p = self.thompson_sample(s)
            else:
                p = self.posterior_mean(s)

            # Penalty for losing strategies (sub-50% means cut allocation hard)
            if p < 0.50:
                p = p ** 2     # square it: 0.4 -> 0.16, very aggressive

            if use_pnl:
                pnl = self.posteriors[s].get("total_pnl", 0)
                if pnl < 0:
                    p *= 0.3   # losing money? cut 70%

            scores[s] = max(0, p)

        # Normalize to weights summing to 1
        total = sum(scores.values())
        if total == 0:
            return {s: 1/len(self.strategies) for s in self.strategies}
        return {s: scores[s] / total for s in self.strategies}

    def weight(self, strategy: str, **kwargs) -> float:
        """Get weight for one specific strategy."""
        return self.weights(**kwargs).get(strategy, 0)

    # -------------------------------------------------------------------
    # REPORTING
    # -------------------------------------------------------------------

    def report(self) -> Dict:
        weights = self.weights()
        return {
            s: {
                "n_trades":      int(self.posteriors[s]["n_trades"]),
                "win_prob_est":  round(self.posterior_mean(s), 3),
                "uncertainty":   round(self.posterior_variance(s) ** 0.5, 3),
                "total_pnl":     round(self.posteriors[s]["total_pnl"], 2),
                "weight":        round(weights[s], 3),
            }
            for s in self.strategies
        }

    def print_report(self):
        W = "\033[0m"; G = "\033[92m"; R = "\033[91m"
        Y = "\033[93m"; C = "\033[96m"; BLD = "\033[1m"

        r = self.report()
        print(f"\n{BLD}  BAYESIAN ALLOCATOR — current beliefs{W}")
        print(f"  {'Strategy':<20} {'N':>5} {'Win%':>7} {'PnL':>10} {'Weight':>9}")
        print(f"  {'-'*55}")
        for s, m in r.items():
            wp = m['win_prob_est']
            wp_col = G if wp >= 0.55 else Y if wp >= 0.45 else R
            pnl_col = G if m['total_pnl'] > 0 else R
            wt_col = G if m['weight'] > 0.5 else Y if m['weight'] > 0.2 else R
            print(f"  {C}{s:<20}{W} {m['n_trades']:>5} "
                  f"{wp_col}{wp*100:>6.1f}%{W} "
                  f"{pnl_col}${m['total_pnl']:>+9.2f}{W} "
                  f"{wt_col}{m['weight']*100:>7.1f}%{W}")


if __name__ == "__main__":
    ba = BayesianAllocator(strategies=["MOMENTUM", "MEAN_REVERSION", "FUNDING_ARB"])

    # Simulate the actual results from the database
    print("Simulating realized trade history...")

    # MOMENTUM: 75 trades, 72% WR, +$114 PnL  -> 54 wins, 21 losses
    for i in range(54): ba.update("MOMENTUM", won=True, pnl=2.5)
    for i in range(21): ba.update("MOMENTUM", won=False, pnl=-2.0)

    # MEAN_REVERSION: 240 trades, 65% WR, +$168 PnL -> 156 wins, 84 losses
    for i in range(156): ba.update("MEAN_REVERSION", won=True, pnl=1.5)
    for i in range(84):  ba.update("MEAN_REVERSION", won=False, pnl=-1.3)

    # FUNDING_ARB: 57 trades, 22.8% WR, -$44 PnL  -> 13 wins, 44 losses
    for i in range(13): ba.update("FUNDING_ARB", won=True, pnl=0.5)
    for i in range(44): ba.update("FUNDING_ARB", won=False, pnl=-1.2)

    ba.print_report()

    print(f"\n  System now allocates capital automatically based on realized edge.")
    print(f"  FUNDING_ARB gets near-zero weight — no manual config change needed.\n")
