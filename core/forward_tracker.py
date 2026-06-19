"""
MULTI-SESSION FORWARD TRACKER
=============================
The piece that makes a REAL forward record possible.

Unlike the holdout-replay in run_paper_trading.py (which enters a trade in the
past and fast-forwards through bars it already has — i.e. just backtesting on an
older window), this tracker trades into a future it cannot see:

  • Each real calendar day you run ONE tick.
  • A position opens at TODAY's real price and is PERSISTED to the database.
  • It stays open across days/sessions. It is closed ONLY when a genuinely
    FUTURE day's real price trips an exit (10% hard stop, MA30 trend-break, or
    60-day timeout) — exactly the strategy's live rules.
  • No look-ahead: entry uses today's data; every exit decision uses only data
    available up to the day it's made.

Over ~90 daily ticks this accumulates an honest forward track record — the one
number that actually decides whether real money is justified. Outcomes feed the
LearningEngine so the bandit learns from real forward results, not synthetic.

Asset classes: crypto (Binance) and forex (Frankfurter/ECB), with asset-aware
momentum thresholds.

State lives in SQLite:
  forward_positions   one row per position (OPEN or CLOSED)
  forward_meta        last_tick_date, starting/working capital

CLI:
  python3 core/forward_tracker.py            # run today's tick + report
  python3 core/forward_tracker.py --status   # report only, no tick
  python3 core/forward_tracker.py --force    # tick even if already ran today
"""

import os
import sys
import json
import sqlite3
from datetime import datetime, timezone, date

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from core.learning_engine import LearningEngine
from scanners.crypto import CryptoScanner

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "quant_agent.db")

# ANSI
W = "\033[0m"; G = "\033[92m"; R = "\033[91m"; Y = "\033[93m"
C = "\033[96m"; M = "\033[95m"; B = "\033[1m"

# Strategy parameters (mirror core/strategies_final.py)
HARD_STOP_PCT   = 0.10
MAX_HOLD_DAYS   = 60
MAX_CONCURRENT  = 4
MA_EXIT         = 30
POSITION_PCT    = config.MAX_POSITION_PCT     # 10%

# Crypto thresholds
CRYPTO_LONG  = 0.05
CRYPTO_SHORT = -0.10
CRYPTO_LONG_ONLY = {"BTCUSDT", "BNBUSDT"}

# Edge profile (consistent with the live signal engine, for the bandit/calib)
ADAPTIVE_WIN_PROB  = 0.62
ADAPTIVE_EDGE_BASE = 0.045


class ForwardTracker:

    def __init__(self):
        self.learner = LearningEngine()
        try:
            self.learner.load()
        except Exception:
            pass
        self._ensure_schema()
        self.crypto = CryptoScanner()
        self.crypto_pairs = ["BTCUSDT", "ETHUSDT", "SOLUSDT",
                             "BNBUSDT", "AVAXUSDT", "LINKUSDT"]
        # Forex optional — never block on the feed
        try:
            from scanners.forex import (ForexScanner, FOREX_LONG_THRESHOLD,
                                        FOREX_SHORT_THRESHOLD)
            self.forex = ForexScanner()
            self.forex_pairs = self.forex.SCAN_PAIRS
            self.fx_long  = FOREX_LONG_THRESHOLD
            self.fx_short = FOREX_SHORT_THRESHOLD
        except Exception:
            self.forex = None
            self.forex_pairs = []
            self.fx_long = self.fx_short = None

    # ------------------------------------------------------------------
    # Schema / persistence
    # ------------------------------------------------------------------
    def _db(self):
        return sqlite3.connect(DB_PATH)

    def _ensure_schema(self):
        con = self._db()
        con.execute("""
            CREATE TABLE IF NOT EXISTS forward_positions (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol        TEXT, asset_class TEXT, direction TEXT,
                status        TEXT DEFAULT 'OPEN',
                entry_date    TEXT, entry_price REAL, size REAL,
                stop_pct      REAL, stop_price REAL,
                win_prob      REAL, ret_30 REAL,
                exit_date     TEXT, exit_price REAL, exit_reason TEXT,
                days_held     INTEGER, pnl_pct REAL, net_pnl REAL
            )""")
        con.execute("""
            CREATE TABLE IF NOT EXISTS forward_meta (
                k TEXT PRIMARY KEY, v TEXT
            )""")
        # Records each calendar day a tick ACTUALLY ran (not skipped). Forward
        # days = COUNT of these, NOT calendar span — a missed day (Mac asleep at
        # 9am) must NOT count as forward evidence we never actually observed.
        con.execute("""
            CREATE TABLE IF NOT EXISTS forward_ticks (
                tick_date TEXT PRIMARY KEY, ran_at TEXT
            )""")
        con.commit(); con.close()

    def _meta_get(self, k, default=None):
        con = self._db()
        row = con.execute("SELECT v FROM forward_meta WHERE k=?", (k,)).fetchone()
        con.close()
        return row[0] if row else default

    def _meta_set(self, k, v):
        con = self._db()
        con.execute("INSERT INTO forward_meta (k,v) VALUES (?,?) "
                    "ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, str(v)))
        con.commit(); con.close()

    def _open_positions(self):
        con = self._db(); con.row_factory = sqlite3.Row
        rows = con.execute("SELECT * FROM forward_positions WHERE status='OPEN'").fetchall()
        con.close()
        return [dict(r) for r in rows]

    def _capital(self):
        v = self._meta_get("capital")
        return float(v) if v is not None else config.PAPER_CAPITAL

    # ------------------------------------------------------------------
    # Signal logic (asset-aware ADAPTIVE momentum) — uses only data <= today
    # ------------------------------------------------------------------
    def _signal(self, sym, closes, asset_class):
        if len(closes) < 51:
            return None
        price = closes[-1]
        ret30 = (closes[-1] - closes[-31]) / closes[-31]
        ma50  = float(np.mean(closes[-50:]))
        ma20  = float(np.mean(closes[-20:]))

        if asset_class == "crypto":
            long_t, short_t, long_only = CRYPTO_LONG, CRYPTO_SHORT, CRYPTO_LONG_ONLY
        else:
            long_t, short_t, long_only = self.fx_long, self.fx_short, set()

        direction = None
        if ret30 > long_t and price > ma50 and price > ma20:
            direction = "LONG"; conf = min(1.0, ret30 / (3 * long_t))
        elif ret30 < short_t and price < ma50 and price < ma20 and sym not in long_only:
            direction = "SHORT"; conf = min(1.0, abs(ret30) / (3 * abs(short_t)))
        else:
            return None

        win_prob = ADAPTIVE_WIN_PROB + conf * 0.05
        edge     = ADAPTIVE_EDGE_BASE + abs(ret30) * 0.3
        return {
            "symbol": sym, "direction": direction, "price": price,
            "ret_30": round(ret30, 4), "win_prob": round(win_prob, 4),
            "edge": round(edge, 4), "stop_pct": HARD_STOP_PCT,
            "target_pct": round(max(edge * 3.0, 0.06), 4),
            "asset_class": asset_class,
        }

    # ------------------------------------------------------------------
    # The daily tick
    # ------------------------------------------------------------------
    def tick(self, force=False):
        today = date.today().isoformat()
        last  = self._meta_get("last_tick_date")
        if last == today and not force:
            return {"skipped": True, "reason": f"already ticked today ({today})"}

        # starting capital bookkeeping
        if self._meta_get("capital") is None:
            self._meta_set("capital", config.PAPER_CAPITAL)
            self._meta_set("start_capital", config.PAPER_CAPITAL)
            self._meta_set("start_date", today)

        # 1) Fetch fresh live data for everything we might touch
        market = {}   # sym -> {"closes":[...], "price":x, "ma30":x, "asset":..}
        feeds = [("crypto", self.crypto, self.crypto_pairs)]
        if self.forex:
            feeds.append(("forex", self.forex, self.forex_pairs))
        for asset, scanner, pairs in feeds:
            for sym in pairs:
                try:
                    k = scanner.fetch_klines(sym, "1d", 80)
                    closes = [x["close"] for x in k]
                    if len(closes) < 51:
                        continue
                    market[sym] = {
                        "closes": closes, "price": closes[-1],
                        "ma30": float(np.mean(closes[-MA_EXIT:])), "asset": asset,
                    }
                except Exception:
                    continue

        closed_today = self._manage_open_positions(market, today)
        opened_today = self._scan_entries(market, today)

        # 2) persist tick + learner
        self._meta_set("last_tick_date", today)
        con = self._db()
        con.execute("INSERT OR IGNORE INTO forward_ticks (tick_date, ran_at) "
                    "VALUES (?,?)", (today, datetime.now(timezone.utc).isoformat()))
        con.commit(); con.close()
        try:
            self.learner.save()
        except Exception:
            pass

        return {"skipped": False, "date": today,
                "closed": closed_today, "opened": opened_today,
                "market_symbols": len(market)}

    def _manage_open_positions(self, market, today):
        closed = []
        con = self._db(); con.row_factory = sqlite3.Row
        opens = con.execute("SELECT * FROM forward_positions WHERE status='OPEN'").fetchall()
        for pos in opens:
            pos = dict(pos)
            m = market.get(pos["symbol"])
            if not m:
                continue   # no live price today; leave open
            price = m["price"]; ma30 = m["ma30"]
            is_long = pos["direction"] == "LONG"
            entry = pos["entry_price"]
            days_held = (date.fromisoformat(today)
                         - date.fromisoformat(pos["entry_date"])).days

            reason = None
            if is_long:
                if price < entry * (1 - pos["stop_pct"]):
                    reason = "STOP_LOSS"
                elif price < ma30:
                    reason = "TREND_EXIT"
            else:
                if price > entry * (1 + pos["stop_pct"]):
                    reason = "STOP_LOSS"
                elif price > ma30:
                    reason = "TREND_EXIT"
            if reason is None and days_held >= MAX_HOLD_DAYS:
                reason = "TIMEOUT"

            if reason:
                if is_long:
                    pnl_pct = (price - entry) / entry - 0.003
                else:
                    pnl_pct = (entry - price) / entry - 0.003
                net_pnl = pos["size"] * pnl_pct
                con.execute(
                    "UPDATE forward_positions SET status='CLOSED', exit_date=?, "
                    "exit_price=?, exit_reason=?, days_held=?, pnl_pct=?, net_pnl=? "
                    "WHERE id=?",
                    (today, round(price, 6), reason, days_held,
                     round(pnl_pct * 100, 3), round(net_pnl, 4), pos["id"]))
                # update working capital
                cap = self._capital() + net_pnl
                con.execute("INSERT INTO forward_meta (k,v) VALUES ('capital',?) "
                            "ON CONFLICT(k) DO UPDATE SET v=excluded.v", (str(cap),))
                # feed the learner REAL forward outcome
                try:
                    self.learner.record_outcome(
                        {"symbol": pos["symbol"], "direction": pos["direction"],
                         "win_prob": pos["win_prob"], "ret_30": pos["ret_30"]},
                        pnl_pct)
                except Exception:
                    pass
                closed.append({**pos, "exit_price": price, "reason": reason,
                               "pnl_pct": round(pnl_pct * 100, 2), "days_held": days_held})
        con.commit(); con.close()
        return closed

    def _scan_entries(self, market, today):
        opened = []
        open_syms = {p["symbol"] for p in self._open_positions()}
        n_open = len(open_syms)
        cap = self._capital()

        # rank candidates by |ret_30| strength
        candidates = []
        for sym, m in market.items():
            if sym in open_syms:
                continue
            sig = self._signal(sym, m["closes"], m["asset"])
            if sig:
                candidates.append(sig)
        candidates.sort(key=lambda s: abs(s["ret_30"]), reverse=True)

        con = self._db()
        for sig in candidates:
            if n_open >= MAX_CONCURRENT:
                break
            # bandit gate (the strategy-aligned learner) decides
            scored = self.learner.score_signal(sig)
            if not scored["take"]:
                continue
            size = round(cap * POSITION_PCT * scored["size_mult"], 2)
            size = max(size, 5.0)
            entry = sig["price"]
            stop_price = (entry * (1 - sig["stop_pct"]) if sig["direction"] == "LONG"
                          else entry * (1 + sig["stop_pct"]))
            con.execute(
                "INSERT INTO forward_positions (symbol,asset_class,direction,status,"
                "entry_date,entry_price,size,stop_pct,stop_price,win_prob,ret_30) "
                "VALUES (?,?,?,'OPEN',?,?,?,?,?,?,?)",
                (sig["symbol"], sig["asset_class"], sig["direction"], today,
                 round(entry, 6), size, sig["stop_pct"], round(stop_price, 6),
                 sig["win_prob"], sig["ret_30"]))
            opened.append({**sig, "size": size})
            open_syms.add(sig["symbol"]); n_open += 1
        con.commit(); con.close()
        return opened

    # ------------------------------------------------------------------
    # Stats / reporting
    # ------------------------------------------------------------------
    def forward_stats(self):
        con = self._db(); con.row_factory = sqlite3.Row
        closed = [dict(r) for r in con.execute(
            "SELECT * FROM forward_positions WHERE status='CLOSED'").fetchall()]
        n_open = con.execute(
            "SELECT COUNT(*) FROM forward_positions WHERE status='OPEN'").fetchone()[0]
        con.close()

        start = self._meta_get("start_date")
        last  = self._meta_get("last_tick_date")
        # Forward days = days a tick ACTUALLY ran, NOT calendar span. A missed
        # day (Mac off at 9am) is not forward evidence and must not count.
        con = self._db()
        forward_days = con.execute("SELECT COUNT(*) FROM forward_ticks").fetchone()[0] or 0
        span_days = 0
        if start and last:
            span_days = (date.fromisoformat(last) - date.fromisoformat(start)).days + 1
        con.close()

        stats = {
            "forward_days": forward_days, "span_days": span_days,
            "missed_days": max(0, span_days - forward_days),
            "start_date": start, "last_tick": last,
            "open": n_open, "closed": len(closed),
            "capital": round(self._capital(), 2),
            "start_capital": float(self._meta_get("start_capital", config.PAPER_CAPITAL)),
        }
        if closed:
            rets = np.array([c["pnl_pct"] / 100.0 for c in closed])
            wins = [c for c in closed if c["net_pnl"] > 0]
            stats["win_rate"] = round(len(wins) / len(closed) * 100, 1)
            stats["total_pnl"] = round(sum(c["net_pnl"] for c in closed), 2)
            stats["ret_pct"] = round((stats["capital"] / stats["start_capital"] - 1) * 100, 2)
            if len(rets) >= 2 and rets.std(ddof=1) > 0:
                stats["t_stat"] = round(rets.mean() / (rets.std(ddof=1) / np.sqrt(len(rets))), 2)
            else:
                stats["t_stat"] = None
        return stats

    def report(self):
        s = self.forward_stats()
        print(f"\n{M}{'='*70}{W}")
        print(f"{B}  FORWARD TRACKER — real day-by-day paper record{W}")
        print(f"{M}{'='*70}{W}\n")

        if not s["start_date"]:
            print(f"  {Y}No forward record yet. Run a tick to start the clock.{W}\n")
            return

        miss = (f"  {Y}({s['missed_days']} day(s) missed){W}" if s.get("missed_days") else "")
        print(f"  {B}Clock{W}   started {C}{s['start_date']}{W}  last tick {C}{s['last_tick']}{W}  "
              f"→ {B}{s['forward_days']} forward day(s){W}{miss}")
        print(f"  {B}Capital{W} ${s['start_capital']:.2f} → "
              f"{(G if s['capital']>=s['start_capital'] else R)}${s['capital']:.2f}{W}  "
              f"({s.get('ret_pct',0):+.2f}%)")
        print(f"  {B}Positions{W} {G}{s['open']} open{W}, {s['closed']} closed")
        if s["closed"]:
            wr = s["win_rate"]
            tcol = G if (s.get("t_stat") or 0) >= 2 else Y
            print(f"  {B}Closed record{W}  win {wr:.0f}%   "
                  f"P&L ${s['total_pnl']:+.2f}   "
                  f"t-stat {tcol}{s.get('t_stat')}{W}")

        # open book detail
        opens = self._open_positions()
        if opens:
            print(f"\n  {B}OPEN POSITIONS{W}")
            print(f"  {'Sym':<9}{'Dir':<7}{'Entry$':>12}{'Entry date':>13}{'Stop$':>12}")
            for p in opens:
                dcol = G if p["direction"] == "LONG" else R
                print(f"  {C}{p['symbol']:<9}{W}{dcol}{p['direction']:<7}{W}"
                      f"{p['entry_price']:>12,.4f}{p['entry_date']:>13}"
                      f"{p['stop_price']:>12,.4f}")

        gate_days = f"{G}✓{W}" if s["forward_days"] >= 90 else f"{R}✗{W}"
        gate_trd  = f"{G}✓{W}" if s["closed"] >= 30 else f"{R}✗{W}"
        gate_t    = f"{G}✓{W}" if (s.get("t_stat") or 0) >= 2 else f"{R}✗{W}"
        print(f"\n  {B}GO-LIVE PROGRESS (real forward evidence){W}")
        print(f"    {gate_days} forward days   {s['forward_days']:>3}/90")
        print(f"    {gate_trd} closed trades   {s['closed']:>3}/30")
        print(f"    {gate_t} t-stat          {str(s.get('t_stat')):>4}/2.0")
        print(f"\n{M}{'='*70}{W}")
        print(f"  Run one tick per real day: {C}python3 core/forward_tracker.py{W}")
        print(f"  This is the ONLY record that counts toward real money.\n")


def main():
    args = set(sys.argv[1:])
    ft = ForwardTracker()

    if "--status" in args:
        ft.report()
        return

    res = ft.tick(force=("--force" in args))
    if res.get("skipped"):
        print(f"\n  {Y}⏸ {res['reason']}{W}")
        print(f"  One tick per calendar day keeps the forward record honest. "
              f"Use --force to override (not recommended).")
        ft.report()
        return

    print(f"\n  {G}✓ Forward tick {res['date']} complete{W} "
          f"— scanned {res['market_symbols']} live markets")
    if res["opened"]:
        print(f"  {G}Opened {len(res['opened'])}:{W} " +
              ", ".join(f"{o['symbol']} {o['direction']}" for o in res["opened"]))
    if res["closed"]:
        print(f"  {C}Closed {len(res['closed'])}:{W} " +
              ", ".join(f"{c['symbol']} {c['reason']} {c['pnl_pct']:+.1f}%"
                        for c in res["closed"]))
    if not res["opened"] and not res["closed"]:
        print(f"  No entries or exits today — open book unchanged.")
    ft.report()


if __name__ == "__main__":
    main()
