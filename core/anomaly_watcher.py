"""
ANOMALY WATCHER AGENT
=====================
A market-watching agent that continuously scans the watchlist on LIVE data,
flags statistically unusual conditions ("anomalies"), and routes only the ones
that ALIGN with the proven ADAPTIVE strategy into the trading pipeline — through
the SAME risk + bandit gates, never bypassing them.

Why this design (and what it is NOT):
  - An anomaly is NOT automatically a trade. Most statistical anomalies are
    noise or news-driven moves with no edge. So the watcher's job is to SURFACE
    and RANK unusual conditions, then hand the strategy-aligned ones to the
    existing gates. It adds conviction/visibility; it does not invent edge.
  - It cannot place real orders (no exchange keys, and the strategy edge is
    still statistically unproven). It produces a ranked watch report and an
    "actionable" queue, and can kick off a paper session on the aligned names.

Five detectors, each returns (fired, value, severity 0..1):
  1. PRICE DISLOCATION   |z-score| of price vs 30d mean        (z > 2.5)
  2. RETURN OUTLIER      robust modified z-score (MAD) of the
                         latest daily return                   (|mz| > 3.5)
  3. VOLUME SPIKE        today's volume / 20d avg volume        (ratio > 2.5)
  4. VOL REGIME SHIFT    recent 10d realized vol / prior 30d    (ratio > 1.8)
  5. MOMENTUM EXTREME    30d return beyond strategy thresholds  (>+5% / <-10%)

Composite severity = weighted blend. An anomaly becomes ACTIONABLE only when it
also satisfies the ADAPTIVE entry filter (momentum + MA alignment), so the
agent routes exactly what the strategy can actually trade.

State persists to data/anomaly_state.json and an `anomalies` table in the DB.

CLI:
    python3 core/anomaly_watcher.py            # one live scan, ranked report
    python3 core/anomaly_watcher.py --json     # machine-readable
    python3 core/anomaly_watcher.py --act      # scan + run a paper session on
                                               # the strategy-aligned anomalies
"""

import os
import sys
import json
import sqlite3
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.math_engine import calculate_zscore, garch_volatility_estimate
from scanners.crypto import CryptoScanner

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE_FILE = os.path.join(ROOT, "data", "anomaly_state.json")
DB_PATH    = os.path.join(ROOT, "quant_agent.db")

# ANSI
W = "\033[0m"; G = "\033[92m"; R = "\033[91m"; Y = "\033[93m"
C = "\033[96m"; M = "\033[95m"; B = "\033[1m"

# Detector thresholds
Z_PRICE_TRIGGER   = 2.5     # price standard deviations from 30d mean
RET_MZ_TRIGGER    = 3.5     # robust modified z-score of latest return
VOL_SPIKE_TRIGGER = 2.5     # volume vs 20d average
VOL_REGIME_TRIGGER= 1.8     # recent vol vs prior baseline
LONG_MOMENTUM     = 0.05    # +5% 30d return (strategy long filter)
SHORT_MOMENTUM    = -0.10   # -10% 30d return (strategy short filter)
LONG_ONLY         = {"BTCUSDT", "BNBUSDT"}   # never short these (matches strategy)

# Composite severity weights (sum to 1.0)
WEIGHTS = {
    "price_dislocation": 0.22,
    "return_outlier":    0.24,
    "volume_spike":      0.18,
    "vol_regime":        0.16,
    "momentum_extreme":  0.20,
}

# An anomaly is "significant" enough to report at/above this composite severity
REPORT_SEVERITY   = 0.30
# ...and "actionable" (route to strategy) at/above this AND with strategy align
ACTION_SEVERITY   = 0.45


class AnomalyWatcher:
    PAIRS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "AVAXUSDT", "LINKUSDT"]

    def __init__(self, pairs=None, scanner=None, asset_class="crypto",
                 long_threshold=None, short_threshold=None, long_only=None):
        # Asset-class aware. Crypto and FX have very different volatility, so
        # the momentum thresholds that define an "extreme" move must scale per
        # asset class (a +5% 30d move is normal for crypto, enormous for FX).
        self.asset_class = asset_class
        self.scanner = scanner or CryptoScanner()
        self.pairs   = pairs or self.PAIRS
        self.long_threshold  = (LONG_MOMENTUM  if long_threshold  is None
                                else long_threshold)
        self.short_threshold = (SHORT_MOMENTUM if short_threshold is None
                                else short_threshold)
        self.long_only = LONG_ONLY if long_only is None else set(long_only)
        self.results = []     # per-symbol anomaly dicts
        self.errors  = []

    @classmethod
    def forex(cls):
        """Factory: an FX watcher with the right scanner and FX-scaled thresholds."""
        from scanners.forex import (ForexScanner, FOREX_LONG_THRESHOLD,
                                     FOREX_SHORT_THRESHOLD)
        sc = ForexScanner()
        return cls(pairs=sc.SCAN_PAIRS, scanner=sc, asset_class="forex",
                   long_threshold=FOREX_LONG_THRESHOLD,
                   short_threshold=FOREX_SHORT_THRESHOLD,
                   long_only=set())   # FX has no long-only restriction

    # ------------------------------------------------------------------
    # Detectors — each returns (fired: bool, value: float, severity: 0..1)
    # ------------------------------------------------------------------
    @staticmethod
    def _price_dislocation(closes):
        z = calculate_zscore(closes, 30).get("zscore", 0.0)
        sev = min(1.0, abs(z) / 4.0)          # |z|>=4 -> full severity
        return abs(z) >= Z_PRICE_TRIGGER, round(z, 2), round(sev, 3)

    @staticmethod
    def _return_outlier(closes):
        rets = np.diff(closes) / np.array(closes[:-1])
        if len(rets) < 20:
            return False, 0.0, 0.0
        med = np.median(rets[:-1])
        mad = np.median(np.abs(rets[:-1] - med)) or 1e-9
        # 0.6745 scales MAD to be comparable to a standard deviation
        mz = 0.6745 * (rets[-1] - med) / mad
        sev = min(1.0, abs(mz) / 6.0)         # |mz|>=6 -> full severity
        return abs(mz) >= RET_MZ_TRIGGER, round(float(mz), 2), round(float(sev), 3)

    @staticmethod
    def _volume_spike(volumes):
        if len(volumes) < 21 or np.mean(volumes[-21:-1]) == 0:
            return False, 0.0, 0.0
        ratio = volumes[-1] / np.mean(volumes[-21:-1])
        sev = min(1.0, (ratio - 1.0) / 4.0)   # 5x -> full severity
        return ratio >= VOL_SPIKE_TRIGGER, round(float(ratio), 2), round(float(max(0, sev)), 3)

    @staticmethod
    def _vol_regime(closes):
        rets = np.diff(closes) / np.array(closes[:-1])
        if len(rets) < 40:
            return False, 0.0, 0.0
        recent = np.std(rets[-10:])
        prior  = np.std(rets[-40:-10]) or 1e-9
        ratio  = recent / prior
        sev = min(1.0, (ratio - 1.0) / 2.5)   # 3.5x -> full severity
        return ratio >= VOL_REGIME_TRIGGER, round(float(ratio), 2), round(float(max(0, sev)), 3)

    def _momentum_extreme(self, closes):
        ret30 = (closes[-1] - closes[-31]) / closes[-31]
        fired = ret30 >= self.long_threshold or ret30 <= self.short_threshold
        # Severity scales with how far past the (asset-class) threshold the move
        # is: full severity at ~2x the threshold. This keeps FX and crypto on a
        # comparable 0..1 scale despite very different absolute move sizes.
        if ret30 >= 0:
            sev = min(1.0, ret30 / (2 * abs(self.long_threshold)))
        else:
            sev = min(1.0, abs(ret30) / (2 * abs(self.short_threshold)))
        return fired, round(float(ret30), 4), round(float(sev), 3)

    # ------------------------------------------------------------------
    # Per-symbol scan
    # ------------------------------------------------------------------
    def scan_symbol(self, sym):
        klines = self.scanner.fetch_klines(sym, "1d", 80)
        if len(klines) < 65:
            self.errors.append(sym)
            return None

        closes  = [k["close"]  for k in klines]
        volumes = [k["volume"] for k in klines]
        price   = closes[-1]
        ma_50   = float(np.mean(closes[-50:]))
        ma_20   = float(np.mean(closes[-20:]))

        det = {}
        det["price_dislocation"] = self._price_dislocation(closes)
        det["return_outlier"]    = self._return_outlier(closes)
        det["volume_spike"]      = self._volume_spike(volumes)
        det["vol_regime"]        = self._vol_regime(closes)
        det["momentum_extreme"]  = self._momentum_extreme(closes)

        composite = round(float(sum(WEIGHTS[k] * det[k][2] for k in det)), 3)
        fired = [k for k in det if bool(det[k][0])]

        # Strategy alignment: does this anomaly map to an ADAPTIVE entry?
        ret30 = det["momentum_extreme"][1]
        direction = None
        if ret30 >= self.long_threshold and price > ma_50 and price > ma_20:
            direction = "LONG"
        elif (ret30 <= self.short_threshold and price < ma_50 and price < ma_20
              and sym not in self.long_only):
            direction = "SHORT"

        # Actionable = strategy-aligned AND the momentum signal is CORROBORATED
        # by at least one independent statistical anomaly (price dislocation,
        # return outlier, volume spike, or vol-regime shift). A lone momentum
        # reading is just trend; a momentum move confirmed by a genuine outlier
        # is the kind of dislocation the strategy is built to exploit. The
        # composite floor (REPORT_SEVERITY) guards against edge cases.
        momentum_fired   = bool(det["momentum_extreme"][0])
        corroborators    = [det["price_dislocation"][0], det["return_outlier"][0],
                            det["volume_spike"][0], det["vol_regime"][0]]
        corroborated     = any(bool(c) for c in corroborators)
        actionable = bool(
            direction is not None
            and momentum_fired
            and corroborated
            and composite >= REPORT_SEVERITY
        )

        # Human label for the dominant anomaly
        dominant = max(det, key=lambda k: det[k][2]) if fired else None

        return {
            "symbol":     sym,
            "price":      round(price, 4),
            "composite":  composite,
            "fired":      fired,
            "dominant":   dominant,
            "direction":  direction,        # strategy-aligned direction or None
            "actionable": actionable,
            "ret_30":     ret30,
            "detectors":  {k: {"fired": bool(det[k][0]),
                                "value": float(det[k][1]),
                                "sev": float(det[k][2])}
                           for k in det},
            "ts":         datetime.now(timezone.utc).isoformat(),
        }

    def scan(self):
        self.results = []
        for sym in self.pairs:
            try:
                r = self.scan_symbol(sym)
                if r:
                    self.results.append(r)
            except Exception as e:
                self.errors.append(f"{sym}: {e}")
        # Rank by composite severity, highest first
        self.results.sort(key=lambda x: x["composite"], reverse=True)
        return self.results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _ensure_table(self):
        try:
            con = sqlite3.connect(DB_PATH)
            con.execute("""
                CREATE TABLE IF NOT EXISTS anomalies (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts          TEXT,
                    symbol      TEXT,
                    composite   REAL,
                    dominant    TEXT,
                    direction   TEXT,
                    actionable  INTEGER,
                    ret_30      REAL,
                    fired       TEXT
                )""")
            con.commit(); con.close()
        except Exception:
            pass

    def save(self):
        # JSON snapshot
        os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
        with open(STATE_FILE, "w") as f:
            json.dump({"scanned_at": datetime.now(timezone.utc).isoformat(),
                       "results": self.results, "errors": self.errors}, f, indent=2)
        # DB log (only meaningful anomalies)
        self._ensure_table()
        try:
            con = sqlite3.connect(DB_PATH)
            for r in self.results:
                if r["composite"] >= REPORT_SEVERITY:
                    con.execute(
                        "INSERT INTO anomalies (ts,symbol,composite,dominant,direction,"
                        "actionable,ret_30,fired) VALUES (?,?,?,?,?,?,?,?)",
                        (r["ts"], r["symbol"], r["composite"], r["dominant"],
                         r["direction"], int(r["actionable"]), r["ret_30"],
                         ",".join(r["fired"])))
            con.commit(); con.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    def actionable(self):
        return [r for r in self.results if r["actionable"]]

    def report(self):
        print(f"\n{M}{'='*72}{W}")
        print(f"{B}  ANOMALY WATCHER — live {self.asset_class.upper()} scan{W}")
        print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}   "
              f"watchlist: {', '.join(self.pairs)}{W}")
        print(f"  thresholds: long > {self.long_threshold*100:+.1f}%  "
              f"short < {self.short_threshold*100:+.1f}%  (asset: {self.asset_class})")
        print(f"{M}{'='*72}{W}\n")

        flagged = [r for r in self.results if r["composite"] >= REPORT_SEVERITY]
        if not flagged:
            print(f"  {G}No significant anomalies.{W} Market within normal statistical range.")
        else:
            print(f"  {'Sym':<9}{'Sev':>6}  {'Dominant':<18}{'Mom30':>8}  Align  Detectors fired")
            print(f"  {'-'*68}")
            for r in flagged:
                sev = r["composite"]
                col = R if sev >= ACTION_SEVERITY else Y
                align = (f"{G}{r['direction']}{W}" if r["direction"]
                         else f"{C}watch{W}")
                star = f" {R}{B}◄ ACTIONABLE{W}" if r["actionable"] else ""
                print(f"  {C}{r['symbol']:<9}{W}{col}{sev:>6.2f}{W}  "
                      f"{(r['dominant'] or '-'):<18}{r['ret_30']*100:>+7.1f}%  "
                      f"{align:<14} {', '.join(r['fired']) or '-'}{star}")

        act = self.actionable()
        print(f"\n  {B}Actionable (anomaly + strategy aligned):{W} "
              f"{G if act else Y}{len(act)}{W}")
        for r in act:
            print(f"    • {r['symbol']} {r['direction']} "
                  f"(severity {r['composite']:.2f}, mom {r['ret_30']*100:+.1f}%)")
        if act:
            print(f"\n  These route through the SAME risk + bandit gates as any signal —")
            print(f"  the watcher surfaces them, the gates still decide. Run with --act.")
        if self.errors:
            print(f"\n  {Y}data unavailable:{W} {', '.join(map(str, self.errors))}")
        print()


def main():
    args = set(sys.argv[1:])
    # --forex scans FX majors (Frankfurter/ECB) with FX-scaled thresholds;
    # --all scans both crypto and forex; default is crypto.
    if "--all" in args:
        watchers = [AnomalyWatcher(), AnomalyWatcher.forex()]
    elif "--forex" in args:
        watchers = [AnomalyWatcher.forex()]
    else:
        watchers = [AnomalyWatcher()]

    all_results, all_actionable, all_errors = [], [], []
    for w in watchers:
        w.scan()
        w.save()
        all_results.extend(w.results)
        all_actionable.extend([r["symbol"] for r in w.actionable()])
        all_errors.extend(w.errors)

    if "--json" in args:
        print(json.dumps({"results": all_results,
                          "actionable": all_actionable,
                          "errors": all_errors}, indent=2))
        return

    for w in watchers:
        w.report()

    if "--act" in args:
        act = [r for w in watchers for r in w.actionable()]
        if not act:
            print(f"  {Y}Nothing actionable to route this scan.{W}\n")
            return
        print(f"  {C}Routing {len(act)} anomaly(ies) into a paper session "
              f"through the risk gates...{W}\n")
        try:
            from run_paper_trading import run_session
            run_session()
        except Exception as e:
            print(f"  {R}Could not run paper session:{W} {e}")
        return

    return


if __name__ == "__main__":
    main()
