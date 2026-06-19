"""
CRYPTO MARKET SCANNER
======================
Scans crypto markets for:
1. Funding Rate Arbitrage  → Earn 8-40% APY with low risk
2. Cross-exchange price differences
3. Mean reversion signals (Z-score based)
4. Momentum signals

Uses public APIs — no API key needed for scanning.
Add API keys in config.py for live trading.
"""

import requests
import time
import numpy as np
from datetime import datetime
from typing import List, Dict, Optional
from core.math_engine import (
    calculate_zscore, hurst_exponent,
    momentum_signal, garch_volatility_estimate,
    kelly_criterion
)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


class CryptoScanner:
    """
    Multi-strategy crypto scanner.
    Works 24/7 — crypto never sleeps.
    """

    BINANCE_URL  = "https://api.binance.com/api/v3"
    COINGECKO_URL = "https://api.coingecko.com/api/v3"

    # Top liquid pairs to scan
    SCAN_PAIRS = [
        "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT",
        "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "MATICUSDT",
        "LINKUSDT", "DOTUSDT", "UNIUSDT", "ATOMUSDT"
    ]

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "QuantAgent/1.0"})
        self.price_cache = {}

    #
    # DATA FETCHING
    #

    def fetch_price(self, symbol: str) -> Optional[float]:
        """Fetch current price from Binance."""
        try:
            r = self.session.get(
                f"{self.BINANCE_URL}/ticker/price",
                params={"symbol": symbol},
                timeout=5
            )
            r.raise_for_status()
            price = float(r.json()["price"])
            self.price_cache[symbol] = price
            return price
        except Exception:
            return None

    def fetch_klines(
        self, symbol: str, interval: str = "1d", limit: int = 100
    ) -> List[Dict]:
        """
        Fetch OHLCV candlestick data.
        interval: 1m, 5m, 15m, 1h, 4h, 1d
        """
        try:
            r = self.session.get(
                f"{self.BINANCE_URL}/klines",
                params={"symbol": symbol, "interval": interval, "limit": limit},
                timeout=10
            )
            r.raise_for_status()
            klines = r.json()

            return [{
                "timestamp": k[0],
                "open":      float(k[1]),
                "high":      float(k[2]),
                "low":       float(k[3]),
                "close":     float(k[4]),
                "volume":    float(k[5]),
            } for k in klines]
        except Exception as e:
            print(f" [WARN] Error fetching {symbol} klines: {e}")
            return []

    def fetch_funding_rates(self) -> List[Dict]:
        """
        Fetch perpetual futures funding rates.
        Positive rate = longs pay shorts (short the perp = earn funding)
        Negative rate = shorts pay longs (long the perp = earn funding)
        """
        try:
            r = self.session.get(
                "https://fapi.binance.com/fapi/v1/premiumIndex",
                timeout=10
            )
            r.raise_for_status()
            data = r.json()

            rates = []
            for item in data:
                symbol = item.get("symbol", "")
                if not symbol.endswith("USDT"):
                    continue

                rate = float(item.get("lastFundingRate", 0))
                price = float(item.get("indexPrice", 0))

                # Annualized rate (funding paid every 8 hours = 3x per day)
                annualized = rate * 3 * 365 * 100

                if abs(annualized) >= 10:  # Only show 10%+ APY
                    rates.append({
                        "symbol":           symbol,
                        "funding_rate_8h":  round(rate * 100, 4),
                        "annualized_pct":   round(annualized, 2),
                        "index_price":      round(price, 4),
                        "direction":        "SHORT_PERP" if rate > 0 else "LONG_PERP",
                        "risk":             "LOW-MEDIUM",
                    })

            rates.sort(key=lambda x: abs(x["annualized_pct"]), reverse=True)
            return rates[:10]  # Top 10

        except Exception as e:
            print(f" [WARN] Funding rate fetch error: {e}")
            return []

    def fetch_24hr_stats(self, symbol: str) -> Optional[Dict]:
        """Fetch 24hr stats for a symbol."""
        try:
            r = self.session.get(
                f"{self.BINANCE_URL}/ticker/24hr",
                params={"symbol": symbol},
                timeout=5
            )
            r.raise_for_status()
            d = r.json()
            return {
                "symbol":        symbol,
                "price_change":  float(d["priceChangePercent"]),
                "volume":        float(d["quoteVolume"]),
                "high":          float(d["highPrice"]),
                "low":           float(d["lowPrice"]),
                "close":         float(d["lastPrice"]),
            }
        except Exception:
            return None

    #
    # STRATEGY 1: Funding Rate Arbitrage
    #

    def find_funding_rate_opportunities(self) -> List[Dict]:
        """
        FUNDING RATE ARBITRAGE — One of the safest crypto strategies.

        How it works:
          When funding rate is very positive (longs pay shorts):
          → Buy spot BTC + Short BTC perpetual = market neutral
          → You earn the funding rate with near-zero directional risk

        Risk: Exchange failure, liquidation risk if not managed

        Returns:
            List of funding rate opportunities with sizing guidance
        """
        print("  Scanning funding rates...")
        rates = self.fetch_funding_rates()

        opportunities = []
        capital_available = (
            config.TOTAL_CAPITAL *
            config.CAPITAL_ALLOCATION["crypto"]
        )

        for rate in rates:
            symbol  = rate["symbol"]
            ann_pct = rate["annualized_pct"]

            if abs(ann_pct) < 15:  # Minimum 15% APY threshold
                continue

            # Kelly sizing for funding arb
            # Win prob ≈ 0.85 (position can still have risks)
            # Win = funding rate per period
            # Loss = execution costs + potential liquidation
            kelly_result = kelly_criterion(
                win_probability=0.82,
                win_payout=abs(rate["funding_rate_8h"]) / 100,
                loss_payout=0.005,     # 0.5% liquidation buffer
                fraction=config.KELLY_FRACTION
            )

            position_size = min(
                kelly_result["safe_kelly"] * capital_available,
                capital_available * config.MAX_POSITION_PCT * 2  # Allow 20% for arb
            )

            opportunities.append({
                "type":            "FUNDING_RATE_ARB",
                "symbol":          symbol,
                "funding_8h":      rate["funding_rate_8h"],
                "annualized_pct":  ann_pct,
                "direction":       rate["direction"],
                "position_size":   round(position_size, 2),
                "risk":            "LOW-MEDIUM",
                "kelly_fraction":  kelly_result["safe_kelly"],
                "monthly_income":  round(position_size * ann_pct / 100 / 12, 2),
                "action": (
                    f"{rate['direction']} on {symbol}\n"
                    f"  Spot BUY + Perp SHORT = delta neutral\n"
                    f"  Earning {ann_pct:.1f}% APY on ${position_size:.0f}"
                ),
                "explanation": (
                    f"Funding rate: {rate['funding_rate_8h']:.4f}% per 8h "
                    f"= {ann_pct:.1f}% annualized\n"
                    f"Position: ${position_size:.0f} | Monthly: ${position_size * ann_pct/100/12:.0f}"
                )
            })

        return opportunities

    #
    # STRATEGY 2: Z-Score Mean Reversion Signals
    #

    def find_mean_reversion_signals(
        self, lookback: int = 30
    ) -> List[Dict]:
        """
        Find crypto assets that have deviated significantly from their
        recent average — likely to mean revert.

        Uses Z-score: trade when |Z| > 2.0
        """
        print("  Computing mean reversion signals...")
        signals = []

        for pair in self.SCAN_PAIRS:
            klines = self.fetch_klines(pair, interval="1d", limit=lookback + 10)
            if len(klines) < lookback:
                continue

            closes = [k["close"] for k in klines]
            returns = [
                (closes[i] - closes[i-1]) / closes[i-1]
                for i in range(1, len(closes))
            ]

            # Z-Score
            z_result = calculate_zscore(closes, lookback=lookback)

            # Hurst Exponent
            h_result = hurst_exponent(closes)

            # GARCH volatility
            garch = garch_volatility_estimate(returns)

            # Only signal if Hurst < 0.5 (mean-reverting regime)
            if h_result["hurst"] > 0.55:
                continue

            zscore = z_result["zscore"]

            if abs(zscore) >= 2.0:
                direction = "LONG" if zscore < -2.0 else "SHORT"
                strength  = "STRONG" if abs(zscore) >= 2.5 else "NORMAL"

                # Adjust size by volatility regime
                vol_mult = garch.get("sizing_multiplier", 1.0)
                capital  = config.TOTAL_CAPITAL * config.CAPITAL_ALLOCATION["crypto"]
                position = capital * config.MAX_POSITION_PCT * vol_mult

                signals.append({
                    "type":             "MEAN_REVERSION",
                    "symbol":           pair,
                    "zscore":           zscore,
                    "direction":        direction,
                    "strength":         strength,
                    "current_price":    closes[-1],
                    "mean_price":       z_result["mean"],
                    "pct_from_mean":    z_result["pct_from_mean"],
                    "hurst":            h_result["hurst"],
                    "daily_vol":        garch.get("annual_vol", 0),
                    "position_size":    round(position, 2),
                    "vol_regime":       garch.get("regime", "UNKNOWN"),
                    "sizing_mult":      vol_mult,
                    "exit_at_zscore":   0.3,
                    "stop_at_zscore":   3.5,
                    "risk":             "MEDIUM",
                    "explanation": (
                        f"{pair} Z-score = {zscore:.2f} | "
                        f"Price {z_result['pct_from_mean']:+.1f}% from mean\n"
                        f"Hurst = {h_result['hurst']:.3f} (mean-reverting)\n"
                        f"Vol: {garch.get('annual_vol', 0):.1%}/year | "
                        f"Position: ${position:.0f}"
                    )
                })

            time.sleep(0.1)  # Rate limiting

        signals.sort(key=lambda x: abs(x["zscore"]), reverse=True)
        return signals

    #
    # STRATEGY 3: Momentum Signals
    #

    def find_momentum_signals(self) -> List[Dict]:
        """
        Find crypto assets with strong momentum.
        Only trade momentum when Hurst > 0.55 (trending regime).
        """
        print("  Computing momentum signals...")
        signals = []

        for pair in self.SCAN_PAIRS:
            klines = self.fetch_klines(pair, interval="1d", limit=60)
            if len(klines) < 30:
                continue

            closes  = [k["close"] for k in klines]
            returns = [
                (closes[i] - closes[i-1]) / closes[i-1]
                for i in range(1, len(closes))
            ]

            # Hurst Exponent
            h_result = hurst_exponent(closes)

            # Only trade momentum in trending regimes
            if h_result["hurst"] < 0.52:
                continue

            # Momentum signal
            mom = momentum_signal(closes, lookback=20, vol_adjust=True)

            # GARCH
            garch = garch_volatility_estimate(returns)

            if abs(mom["signal"]) >= 0.5:
                vol_mult = garch.get("sizing_multiplier", 1.0)
                capital  = config.TOTAL_CAPITAL * config.CAPITAL_ALLOCATION["crypto"]
                position = capital * config.MAX_POSITION_PCT * vol_mult

                signals.append({
                    "type":          "MOMENTUM",
                    "symbol":        pair,
                    "signal":        mom["signal"],
                    "direction":     mom["direction"],
                    "action":        mom["action"],
                    "price_change":  mom["price_change_pct"],
                    "hurst":         h_result["hurst"],
                    "annual_vol":    garch.get("annual_vol", 0),
                    "position_size": round(position, 2),
                    "risk":          "MEDIUM-HIGH",
                    "explanation": (
                        f"{pair} Momentum = {mom['signal']:.3f} | "
                        f"{mom['price_change_pct']:+.1f}% over 20 days\n"
                        f"Hurst = {h_result['hurst']:.3f} (trending)\n"
                        f"Action: {mom['action']}"
                    )
                })

            time.sleep(0.1)

        signals.sort(key=lambda x: abs(x["signal"]), reverse=True)
        return signals

    #
    # FULL SCAN
    #

    def full_scan(self) -> Dict:
        """Run all crypto strategies and return ranked opportunities."""
        print(f"\n{'='*60}")
        print(f" CRYPTO SCAN — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}")

        funding_opps  = self.find_funding_rate_opportunities()
        mean_rev      = self.find_mean_reversion_signals()
        momentum      = self.find_momentum_signals()

        report = {
            "scan_time":             datetime.now().isoformat(),
            "funding_rate_arb":      funding_opps[:3],
            "mean_reversion":        mean_rev[:3],
            "momentum":              momentum[:3],
            "total_opportunities":   len(funding_opps) + len(mean_rev) + len(momentum)
        }

        print(f"\n CRYPTO SCAN RESULTS:")
        print(f" Funding rate arb: {len(funding_opps)}")
        print(f" Mean reversion: {len(mean_rev)}")
        print(f" Momentum signals: {len(momentum)}")

        return report
