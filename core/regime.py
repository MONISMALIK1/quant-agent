"""
LAYER 3 — MARKET REGIME DETECTOR
=================================
Classifies the current market into one of four regimes:
  TRENDING_CALM       - Hurst > 0.55, vol < 40%   -> favor momentum
  MEAN_REVERTING      - Hurst < 0.45, vol < 40%   -> favor mean reversion
  CHAOTIC             - vol > 60%                  -> cut size, avoid both
  MIXED               - everything else            -> reduced confidence

Strategy weighting is then applied based on the regime.
This was the single biggest fix for the -39% backtest.

Usage:
    from core.regime import RegimeDetector
    rd = RegimeDetector()
    regime = rd.classify(closes)
    weight = rd.strategy_weight(regime, "MEAN_REVERSION")
"""

import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from core.math_engine import hurst_exponent


class RegimeDetector:
    """Detects current market regime from price history."""

    # Thresholds calibrated from 2024-2026 crypto data
    HURST_TRENDING       = 0.55
    HURST_MEAN_REVERTING = 0.45
    VOL_CALM             = 0.40   # 40% annualized
    VOL_CHAOTIC          = 0.60   # 60% annualized

    # Strategy weights by regime (how much capital to deploy)
    WEIGHTS = {
        "TRENDING_CALM": {
            "MOMENTUM":       1.00,   # full size
            "MEAN_REVERSION": 0.20,   # heavy penalty — fighting the trend
        },
        "MEAN_REVERTING": {
            "MOMENTUM":       0.20,   # range-bound kills momentum
            "MEAN_REVERSION": 1.00,
        },
        "CHAOTIC": {
            "MOMENTUM":       0.30,   # both strategies get crushed
            "MEAN_REVERSION": 0.30,
        },
        "MIXED": {
            "MOMENTUM":       0.60,
            "MEAN_REVERSION": 0.60,
        },
    }

    def __init__(self, lookback: int = 60):
        self.lookback = lookback

    def classify(self, closes: List[float]) -> Dict:
        """Return a full regime classification with diagnostics."""
        if len(closes) < self.lookback:
            return {
                "regime":     "INSUFFICIENT_DATA",
                "hurst":      None,
                "vol":        None,
                "confidence": 0.0,
            }

        # Hurst exponent on the lookback window
        h_result = hurst_exponent(closes[-self.lookback:])
        hurst = h_result.get("hurst", 0.5)

        # Annualized volatility from log returns
        log_returns = np.diff(np.log(closes[-self.lookback:]))
        vol_annual  = float(np.std(log_returns) * np.sqrt(252))

        regime = self._classify_from_metrics(hurst, vol_annual)
        confidence = self._confidence(hurst, vol_annual, regime)

        return {
            "regime":     regime,
            "hurst":      round(hurst, 3),
            "vol":        round(vol_annual, 3),
            "confidence": round(confidence, 2),
            "diagnostic": self._diagnostic(hurst, vol_annual, regime),
        }

    def _classify_from_metrics(self, hurst: float, vol: float) -> str:
        if vol > self.VOL_CHAOTIC:
            return "CHAOTIC"
        if hurst > self.HURST_TRENDING and vol < self.VOL_CALM:
            return "TRENDING_CALM"
        if hurst < self.HURST_MEAN_REVERTING and vol < self.VOL_CALM:
            return "MEAN_REVERTING"
        return "MIXED"

    def _confidence(self, hurst: float, vol: float, regime: str) -> float:
        """How sure are we about this classification? 0-1 scale."""
        if regime == "TRENDING_CALM":
            return min(1.0, (hurst - 0.5) * 4 + (1 - vol / self.VOL_CALM))
        if regime == "MEAN_REVERTING":
            return min(1.0, (0.5 - hurst) * 4 + (1 - vol / self.VOL_CALM))
        if regime == "CHAOTIC":
            return min(1.0, (vol - self.VOL_CHAOTIC) * 5)
        return 0.5   # MIXED = uncertain by definition

    def _diagnostic(self, hurst: float, vol: float, regime: str) -> str:
        h_desc = "trending" if hurst > 0.55 else "mean-reverting" if hurst < 0.45 else "neutral"
        v_desc = "calm" if vol < 0.40 else "chaotic" if vol > 0.60 else "moderate"
        return f"H={hurst:.2f} ({h_desc}), vol={vol:.2f} ({v_desc}) -> {regime}"

    def strategy_weight(self, regime: str, strategy: str) -> float:
        """
        Position size multiplier based on current regime.
        Returns 0.0 - 1.0.
        """
        weights = self.WEIGHTS.get(regime, {"MOMENTUM": 0.5, "MEAN_REVERSION": 0.5})
        return weights.get(strategy, 0.5)

    def should_trade(self, regime_dict: Dict, strategy: str,
                     min_confidence: float = 0.3) -> tuple:
        """
        Quick gate: should this strategy trade in this regime?
        Returns (bool, multiplier, reason).
        """
        regime = regime_dict.get("regime", "MIXED")
        conf   = regime_dict.get("confidence", 0)

        if regime == "INSUFFICIENT_DATA":
            return False, 0.0, "not enough price history"

        weight = self.strategy_weight(regime, strategy)

        if weight < 0.25:
            return False, weight, f"{strategy} avoided in {regime} regime"

        if conf < min_confidence:
            weight *= 0.5   # halve size when low confidence

        return True, weight, f"{regime} (conf={conf:.2f}) -> weight {weight:.2f}"


if __name__ == "__main__":
    # Quick test against real data
    import json
    with open("data/historical_klines.json") as f:
        data = json.load(f)

    rd = RegimeDetector()
    print("\nREGIME ANALYSIS — last 60 days per symbol:")
    print("-" * 70)
    for sym, klines in data.items():
        closes = [k["close"] for k in klines]
        result = rd.classify(closes)
        print(f"  {sym:<10}  {result['regime']:<18}  {result['diagnostic']}")
