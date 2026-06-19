"""
FOREX SCANNER
=============
Live FX daily data via the Frankfurter API (free, no API key, ECB reference
rates). Mirrors the CryptoScanner interface — fetch_klines(symbol, interval,
limit) returns the SAME list-of-dict shape — so the strategy, anomaly watcher,
and risk pipeline work on FX pairs with no other changes.

Honest notes on the data:
  - Frankfurter publishes ONE reference close per business day (no intraday
    OHLC and no centralized spot-FX volume). So:
      * close  = the real ECB daily rate
      * open   = previous day's close
      * high/low = max/min(close, prev_close)  → a close-to-close true-range
                   proxy so ATR-style calcs aren't zero
      * volume = 0 (spot FX has no consolidated tape)
  - This is enough for a daily-close momentum strategy (MA / 30d return), but
    it is NOT tick or intraday data. Don't pretend otherwise.

  - FX is ~5-10x less volatile than crypto. A +5%/-10% momentum threshold (fine
    for crypto) would essentially never trigger on EURUSD. Callers should use
    FX-appropriate thresholds (see FOREX_LONG_THRESHOLD / SHORT below).
"""

from typing import Dict, List, Optional
from datetime import datetime, timedelta, timezone
import requests

# FX moves far less than crypto — momentum thresholds must be scaled down.
FOREX_LONG_THRESHOLD  = 0.02    # +2% 30d move (vs +5% for crypto)
FOREX_SHORT_THRESHOLD = -0.025  # -2.5% 30d move (vs -10% for crypto)


class ForexScanner:
    """Daily FX scanner backed by the free Frankfurter (ECB) API."""

    BASE_URL = "https://api.frankfurter.app"

    # Liquid majors. Symbols use the standard 6-char BASEQUOTE convention.
    SCAN_PAIRS = [
        "EURUSD", "GBPUSD", "USDJPY",
        "AUDUSD", "USDCAD", "USDCHF",
    ]

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "QuantAgent/1.0"})
        self.price_cache = {}

    # ------------------------------------------------------------------
    @staticmethod
    def _split(symbol: str):
        """'EURUSD' -> ('EUR','USD')."""
        symbol = symbol.upper().replace("=X", "").replace("/", "")
        if len(symbol) != 6:
            raise ValueError(f"Unrecognised FX symbol: {symbol}")
        return symbol[:3], symbol[3:]

    def fetch_price(self, symbol: str) -> Optional[float]:
        """Latest daily reference rate for the pair."""
        try:
            base, quote = self._split(symbol)
            r = self.session.get(f"{self.BASE_URL}/latest",
                                 params={"from": base, "to": quote}, timeout=8)
            r.raise_for_status()
            price = float(r.json()["rates"][quote])
            self.price_cache[symbol] = price
            return price
        except Exception:
            return None

    def fetch_klines(self, symbol: str, interval: str = "1d",
                     limit: int = 100) -> List[Dict]:
        """
        Return up to `limit` daily bars in the SAME format as CryptoScanner:
            [{timestamp, open, high, low, close, volume}, ...]  (oldest -> newest)

        `interval` is accepted for interface compatibility; Frankfurter is
        daily-only, so anything other than '1d' still returns daily bars.
        """
        try:
            base, quote = self._split(symbol)
            # Pad the calendar window: FX has ~5 business days/week + holidays,
            # so request ~1.6x the desired bar count in calendar days.
            cal_days = int(limit * 1.7) + 10
            start = (datetime.now(timezone.utc) - timedelta(days=cal_days)).strftime("%Y-%m-%d")
            r = self.session.get(f"{self.BASE_URL}/{start}..",
                                 params={"from": base, "to": quote}, timeout=12)
            r.raise_for_status()
            rates = r.json().get("rates", {})
            days = sorted(rates.keys())
            if not days:
                return []

            closes = []
            for d in days:
                val = rates[d].get(quote)
                if val is not None:
                    closes.append((d, float(val)))

            klines = []
            prev = closes[0][1]
            for d, close in closes:
                o = prev
                hi = max(close, o)
                lo = min(close, o)
                ts = int(datetime.strptime(d, "%Y-%m-%d")
                         .replace(tzinfo=None).timestamp() * 1000)
                klines.append({
                    "timestamp": ts,
                    "open":   round(o, 6),
                    "high":   round(hi, 6),
                    "low":    round(lo, 6),
                    "close":  round(close, 6),
                    "volume": 0.0,          # spot FX has no consolidated volume
                })
                prev = close
            return klines[-limit:]
        except Exception as e:
            print(f" [WARN] Error fetching {symbol} FX klines: {e}")
            return []


if __name__ == "__main__":
    sc = ForexScanner()
    print("FOREX SCANNER — live daily rates (Frankfurter / ECB)\n")
    for sym in sc.SCAN_PAIRS:
        k = sc.fetch_klines(sym, "1d", 80)
        if not k:
            print(f"  {sym}: <no data>"); continue
        closes = [x["close"] for x in k]
        ret30 = (closes[-1] - closes[-31]) / closes[-31] if len(closes) > 31 else 0
        print(f"  {sym}: {len(k)} bars  last={closes[-1]:.5f}  "
              f"30d={ret30*100:+.2f}%")
