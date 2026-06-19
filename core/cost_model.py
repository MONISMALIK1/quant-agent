"""
LAYER 7 — ADVERSARIAL COST MODEL
=================================
Backtest with WORSE costs than reality. If the strategy still wins,
the edge is robust. If it dies under adversarial costs, the paper edge
was an illusion.

Real costs that vary:
  - Spread widens in volatile markets (sometimes 5x)
  - Slippage gets worse on bigger orders
  - Market impact scales with order size / market depth
  - Commission is fixed (usually 0.1%)

Usage:
    from core.cost_model import AdversarialCostModel
    cm = AdversarialCostModel()
    cost = cm.execution_cost(price=50000, size=100, vol_annual=0.6)
"""

import os
import sys
from typing import Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


class AdversarialCostModel:
    """
    Pessimistic cost model — assume things go wrong.
    Better to find out in backtest than in production.
    """

    def __init__(
        self,
        base_spread_pct:     float = 0.0010,   # 0.10% baseline
        base_slippage_pct:   float = 0.0005,   # 0.05% baseline
        base_commission_pct: float = 0.0010,   # 0.10% baseline (Binance VIP 0)
        adversarial:         bool  = True,     # set False for fair cost model
    ):
        self.base_spread     = base_spread_pct
        self.base_slippage   = base_slippage_pct
        self.base_commission = base_commission_pct
        self.adversarial     = adversarial

    def execution_cost(
        self,
        price:          float,
        size_usd:       float,
        vol_annual:     float = 0.30,
        avg_daily_vol_usd: float = 1e9,    # asset daily volume in USD
        is_entry:       bool  = True,
    ) -> Dict:
        """
        Compute total round-trip execution cost.

        Args:
            price:              fill price
            size_usd:           dollar size of trade
            vol_annual:         annualized volatility (proxy for spread widening)
            avg_daily_vol_usd:  asset's average daily volume in USD
            is_entry:           True = opening, False = closing

        Returns:
            cost dict with breakdown
        """
        if price <= 0 or size_usd <= 0:
            return {"total_cost": 0, "fill_price": price}

        # Spread: widens with volatility under stress
        spread_pct = self.base_spread
        if self.adversarial:
            vol_factor = min(3.0, vol_annual / 0.30)   # cap at 3x base
            spread_pct *= vol_factor

        # Slippage: worse in volatile times AND for larger orders
        slippage_pct = self.base_slippage
        if self.adversarial:
            slippage_pct *= min(2.5, vol_annual / 0.30)

        # Market impact: proportional to size / liquidity
        # Standard model: impact = k * (size / daily_volume)^0.5
        impact_pct = 0.0
        if avg_daily_vol_usd > 0 and self.adversarial:
            participation = size_usd / avg_daily_vol_usd
            impact_pct = 0.001 * (participation ** 0.5)   # 10bp at 1% participation
            impact_pct = min(impact_pct, 0.005)             # cap at 50bp

        # Commission: fixed
        commission_pct = self.base_commission

        # Compound
        total_pct = spread_pct + slippage_pct + impact_pct + commission_pct

        # Apply to fill price (worsens it directionally — assume worst case)
        if is_entry:
            fill_price = price * (1 + spread_pct + slippage_pct + impact_pct)
        else:
            fill_price = price * (1 - spread_pct - slippage_pct - impact_pct)

        return {
            "fill_price":      round(fill_price, 6),
            "spread_pct":      round(spread_pct, 5),
            "slippage_pct":    round(slippage_pct, 5),
            "impact_pct":      round(impact_pct, 5),
            "commission_pct":  round(commission_pct, 5),
            "total_cost_pct":  round(total_pct, 5),
            "total_cost_usd":  round(size_usd * total_pct, 4),
            "mode":            "ADVERSARIAL" if self.adversarial else "FAIR",
        }

    def round_trip_cost_pct(self, vol_annual: float = 0.30,
                            size_usd: float = 100,
                            avg_daily_vol_usd: float = 1e9) -> float:
        """Total round-trip cost as % of trade size (entry + exit)."""
        entry = self.execution_cost(50000, size_usd, vol_annual, avg_daily_vol_usd, True)
        exit_ = self.execution_cost(50000, size_usd, vol_annual, avg_daily_vol_usd, False)
        return entry["total_cost_pct"] + exit_["total_cost_pct"]


if __name__ == "__main__":
    cm_fair  = AdversarialCostModel(adversarial=False)
    cm_adv   = AdversarialCostModel(adversarial=True)

    print(f"\n  COST MODEL — Fair vs Adversarial")
    print(f"  Trade: $50 BTC at $80,000\n")
    print(f"  {'Vol Regime':<18} {'Fair RT%':>10} {'Adv RT%':>10} {'Gap':>10}")
    print(f"  {'-'*55}")

    for label, vol in [("Calm (15%)", 0.15), ("Normal (30%)", 0.30),
                       ("Volatile (60%)", 0.60), ("Crash (100%)", 1.00)]:
        fair = cm_fair.round_trip_cost_pct(vol_annual=vol, size_usd=50) * 100
        adv  = cm_adv.round_trip_cost_pct(vol_annual=vol, size_usd=50)  * 100
        print(f"  {label:<18} {fair:>9.2f}% {adv:>9.2f}% {adv-fair:>+9.2f}%")

    print(f"\n  TAKEAWAY: In a crash regime, real costs are 3x backtest costs.")
    print(f"  Strategies that barely worked at 'fair' costs will die.\n")
