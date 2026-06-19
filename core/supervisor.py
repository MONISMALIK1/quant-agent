"""
SUPERVISOR AGENT — the watchdog that sits on top of everything
================================================================
Keeps the quant system running properly and EFFICIENTLY. It does NOT
trade — it supervises the things that do.

Responsibilities:
  1. HEALTH CHECKS    — data freshness, DB integrity, learning state,
                        risk-engine sanity (detects stuck circuit breaker).
  2. CADENCE GUARD    — enforces ONE real session per calendar day.
                        Fixes the "96 runs in 8 days" evidence-inflation trap.
  3. AUTO-HEAL        — resets a stuck circuit breaker when the real
                        drawdown is back under the limit.
  4. GATE TRACKING    — measures progress toward the 4 go-live gates.
  5. ANOMALY DETECTION— flags problems (no real ADAPTIVE trades, stale
                        data, halted risk engine, DD breach, learning stall).
  6. GUARDED RUN      — runs a paper session ONLY if healthy + cadence OK.

Usage:
  python3 core/supervisor.py            # full status report
  python3 core/supervisor.py --run      # run one guarded session (once/day)
  python3 core/supervisor.py --run --force   # bypass the once-a-day guard
  python3 core/supervisor.py --heal     # just fix a stuck circuit breaker
  python3 core/supervisor.py --json      # machine-readable status
"""

import os
import sys
import json
import sqlite3
from datetime import datetime, timedelta, date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DB_PATH       = os.path.join(ROOT, "quant_agent.db")
RISK_STATE    = os.path.join(ROOT, "risk_state.json")
LEARN_STATE   = os.path.join(ROOT, "data", "learning_state.json")
KLINES        = os.path.join(ROOT, "data", "historical_klines.json")

# Colours
W="\033[0m"; G="\033[92m"; R="\033[91m"; Y="\033[93m"; C="\033[96m"; M="\033[95m"; BLD="\033[1m"


# Go-live gates (must ALL pass before real money)
GATES = {
    "forward_days":         {"target": 90,   "label": "Real forward calendar days",     "cmp": ">="},
    "real_adaptive_trades": {"target": 30,   "label": "Real ADAPTIVE trades executed",  "cmp": ">="},
    "max_drawdown_pct":     {"target": 25.0, "label": "Backtest max drawdown",           "cmp": "<="},
    "t_stat":               {"target": 2.0,  "label": "Statistical significance t-stat", "cmp": ">="},
}


class SupervisorAgent:
    def __init__(self):
        self.issues   = []   # (severity, message)
        self.healed   = []
        self.checks   = {}

    # ------------------------------------------------------------------
    # low-level loaders
    # ------------------------------------------------------------------

    def _load_json(self, path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            return None

    def _db(self):
        if not os.path.exists(DB_PATH):
            return None
        try:
            return sqlite3.connect(DB_PATH)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # 1. HEALTH CHECKS
    # ------------------------------------------------------------------

    def check_data_freshness(self):
        if not os.path.exists(KLINES):
            self.issues.append(("CRIT", "historical_klines.json missing — scanner has no data"))
            self.checks["data_freshness"] = False
            return False
        age_days = (datetime.now() - datetime.fromtimestamp(os.path.getmtime(KLINES))).days
        self.checks["data_age_days"] = age_days
        if age_days > 14:
            self.issues.append(("WARN", f"historical data is {age_days}d old — refresh recommended"))
        self.checks["data_freshness"] = True
        return True

    def check_db_integrity(self):
        db = self._db()
        if db is None:
            self.issues.append(("CRIT", "quant_agent.db missing or unreadable"))
            self.checks["db_ok"] = False
            return False
        try:
            cur = db.cursor()
            tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            needed = {"sessions", "trades", "daily_snapshots", "signals"}
            missing = needed - tables
            if missing:
                self.issues.append(("CRIT", f"DB missing tables: {missing}"))
                self.checks["db_ok"] = False
                return False
            self.checks["db_ok"] = True
            return True
        except Exception as e:
            self.issues.append(("CRIT", f"DB integrity check failed: {e}"))
            self.checks["db_ok"] = False
            return False
        finally:
            db.close()

    def check_learning_state(self):
        s = self._load_json(LEARN_STATE)
        if s is None:
            self.issues.append(("WARN", "learning_state.json missing — run bootstrap"))
            self.checks["learning_ok"] = False
            return False
        n = s.get("total_updates", 0)
        self.checks["learning_outcomes"] = n
        self.checks["learning_arms"] = len(s.get("arms", {}))
        if n == 0:
            self.issues.append(("WARN", "learning engine has 0 outcomes — not learning yet"))
        self.checks["learning_ok"] = True
        return True

    def check_risk_state(self):
        """Detect a stuck circuit breaker — halted but real DD is fine."""
        s = self._load_json(RISK_STATE)
        if s is None:
            self.checks["risk_ok"] = True   # no state yet is fine
            return True
        cap   = s.get("current_capital", 0)
        peak  = s.get("peak_capital", cap)
        halted= s.get("is_halted", False)
        dd    = (peak - cap) / peak * 100 if peak > 0 else 0
        self.checks["risk_halted"]   = halted
        self.checks["risk_drawdown"] = round(dd, 2)
        self.checks["risk_capital"]  = round(cap, 2)
        # Stuck if halted but DD is back under half the 8% limit
        if halted and dd < 4.0:
            self.issues.append(("STUCK", f"circuit breaker HALTED but DD only {dd:.1f}% — auto-heal available"))
            self.checks["risk_ok"] = False
            return False
        self.checks["risk_ok"] = True
        return True

    # ------------------------------------------------------------------
    # 2. CADENCE GUARD
    # ------------------------------------------------------------------

    def last_session_date(self):
        db = self._db()
        if db is None: return None
        try:
            row = db.execute("SELECT MAX(date(start_time)) FROM sessions").fetchone()
            return row[0] if row and row[0] else None
        finally:
            db.close()

    def can_run_today(self):
        """True if no real session has run on today's calendar date yet."""
        last = self.last_session_date()
        today = date.today().isoformat()
        self.checks["last_session_date"] = last
        self.checks["today"] = today
        return last != today

    # ------------------------------------------------------------------
    # 3. AUTO-HEAL
    # ------------------------------------------------------------------

    def heal_stuck_breaker(self):
        """Reset is_halted if drawdown has recovered. Returns True if healed."""
        s = self._load_json(RISK_STATE)
        if s is None: return False
        cap  = s.get("current_capital", 0)
        peak = s.get("peak_capital", cap)
        dd   = (peak - cap) / peak * 100 if peak > 0 else 0
        if s.get("is_halted") and dd < 4.0:
            s["is_halted"]   = False
            s["halt_reason"] = ""
            s["daily_start"] = cap          # reset daily baseline
            s["daily_pnl"]   = 0.0
            s["last_updated"]= datetime.now().isoformat()
            with open(RISK_STATE, "w") as f:
                json.dump(s, f, indent=2)
            self.healed.append(f"circuit breaker reset (DD was {dd:.1f}%, under 4% limit)")
            return True
        return False

    # ------------------------------------------------------------------
    # 4. GATE TRACKING
    # ------------------------------------------------------------------

    def measure_gates(self):
        out = {}

        # Forward evidence comes from the FORWARD TRACKER — the only record of
        # positions opened on a real date and closed on genuinely future prices.
        # The old sessions/trades tables are NOT used here: they contain
        # holdout-replays and the deleted coin-flip trades (not forward proof).
        forward_days  = 0
        real_adaptive = 0
        fwd_t_stat    = None
        try:
            from core.forward_tracker import ForwardTracker
            fs = ForwardTracker().forward_stats()
            forward_days  = fs.get("forward_days", 0) or 0
            real_adaptive = fs.get("closed", 0) or 0
            # Only trust a forward t-stat once there's a real sample.
            if real_adaptive >= 10:
                fwd_t_stat = fs.get("t_stat")
        except Exception:
            pass

        # Max drawdown is a legitimate BACKTEST property of the strategy.
        # The t-stat gate, however, must reflect FORWARD evidence — the backtest
        # t-stat (1.35) was never proof of a live edge. Until the forward record
        # has a real sample, the t-stat gate is unmet (None), which is correct:
        # we do not yet have forward statistical significance.
        max_dd, backtest_t = self._backtest_stats()

        out["forward_days"]         = forward_days
        out["real_adaptive_trades"] = real_adaptive
        out["max_drawdown_pct"]     = max_dd
        out["t_stat"]               = fwd_t_stat          # forward, not backtest
        out["backtest_t_stat"]      = backtest_t          # reference only
        return out

    def _backtest_stats(self):
        """Recompute max DD and t-stat from winning_strategy_trades.json."""
        path = os.path.join(ROOT, "data", "winning_strategy_trades.json")
        trades = self._load_json(path)
        if not trades:
            return None, None
        try:
            from core.sharpe_tracker import SharpeTracker
            # t-stat uses per-trade returns (trade-level statistic).
            returns = [t["net_pnl"] / max(t.get("size", 1), 1) for t in trades]
            t  = SharpeTracker.t_statistic(returns)["t_stat"]
            # Max DD MUST be on the realized EQUITY CURVE, not equal-weighted
            # per-trade returns (which overstate it ~6x for a fractionally-sized
            # strategy). Mirror core/strategies_final.full_evaluate.
            eq = sorted(trades, key=lambda x: (x.get("exit_idx", 0), x.get("entry_idx", 0)))
            cap = 500.0
            equity_returns = []
            for tr in eq:
                prev = cap
                cap += tr["net_pnl"]
                equity_returns.append((cap - prev) / prev if prev > 0 else 0.0)
            dd = SharpeTracker.max_drawdown(equity_returns)["max_dd_pct"]
            return round(dd, 1), round(t, 2)
        except Exception:
            return None, None

    def gate_status(self):
        vals = self.measure_gates()
        rows = []
        passed = 0
        for key, cfg in GATES.items():
            v = vals.get(key)
            tgt = cfg["target"]
            if v is None:
                ok = False
            elif cfg["cmp"] == ">=":
                ok = v >= tgt
            else:
                ok = v <= tgt
            passed += int(ok)
            rows.append((cfg["label"], v, tgt, cfg["cmp"], ok))
        return rows, passed, len(GATES)

    # ------------------------------------------------------------------
    # 5. ANOMALY DETECTION (summary roll-up)
    # ------------------------------------------------------------------

    def check_market_anomalies(self):
        """Run the AnomalyWatcher across BOTH asset classes (crypto + forex)."""
        try:
            from core.anomaly_watcher import AnomalyWatcher
            watchers = [("crypto", AnomalyWatcher())]
            try:
                watchers.append(("forex", AnomalyWatcher.forex()))
            except Exception:
                pass   # FX feed optional — never block on it

            flagged, actionable = 0, []
            for _label, w in watchers:
                w.scan()
                w.save()
                flagged += len([r for r in w.results if r["composite"] >= 0.30])
                actionable += [r["symbol"] + ":" + r["direction"]
                               for r in w.actionable()]

            self.checks["anomaly_scanned"]    = True
            self.checks["anomaly_flagged"]    = flagged
            self.checks["anomaly_actionable"] = actionable
            if actionable:
                self.issues.append(("INFO",
                    "market anomalies aligned with strategy: "
                    + ", ".join(actionable)
                    + " — eligible to route through the gates"))
        except Exception as e:
            self.checks["anomaly_scanned"] = False
            self.issues.append(("WARN", f"anomaly scan failed: {e}"))

    def run_all_checks(self):
        self.issues = []
        self.check_data_freshness()
        self.check_db_integrity()
        self.check_learning_state()
        self.check_risk_state()
        self.check_market_anomalies()

        # evidence-inflation anomaly
        db = self._db()
        if db:
            try:
                days = db.execute("SELECT COUNT(DISTINCT date(start_time)) FROM sessions").fetchone()[0] or 0
                runs = db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] or 0
                if days > 0 and runs / days > 3:
                    self.issues.append(("WARN",
                        f"evidence inflation: {runs} runs across only {days} real days "
                        f"({runs/days:.0f}×/day) — extra runs add no forward proof"))
            finally:
                db.close()

    # ------------------------------------------------------------------
    # 6. GUARDED SESSION RUNNER
    # ------------------------------------------------------------------

    def run_guarded_session(self, force=False):
        self.run_all_checks()

        crit = [m for sev, m in self.issues if sev == "CRIT"]
        if crit:
            print(f"{R}{BLD}  ✗ BLOCKED — critical health issues:{W}")
            for m in crit:
                print(f"    {R}• {m}{W}")
            return False

        # auto-heal a stuck breaker before running
        if not self.checks.get("risk_ok", True):
            if self.heal_stuck_breaker():
                print(f"{G}  ✓ auto-healed: {self.healed[-1]}{W}")

        if not force and not self.can_run_today():
            print(f"{Y}  ⏸ SKIPPED — a session already ran today "
                  f"({self.checks.get('last_session_date')}).{W}")
            print(f"    One real session per calendar day keeps forward evidence honest.")
            print(f"    Use {C}--force{W} only if you understand it doesn't add real proof.")
            return False

        print(f"{G}  ✓ healthy + cadence OK — launching guarded session...{W}\n")
        try:
            from run_paper_trading import run_session
            run_session()
            return True
        except Exception as e:
            print(f"{R}  ✗ session failed: {e}{W}")
            return False

    # ------------------------------------------------------------------
    # REPORTING
    # ------------------------------------------------------------------

    def status_report(self):
        self.run_all_checks()
        print(f"\n{M}{'='*68}{W}")
        print(f"{BLD}  SUPERVISOR AGENT — SYSTEM STATUS{W}")
        print(f"{C}  {datetime.now().strftime('%A %d %B %Y  %H:%M:%S')}{W}")
        print(f"{M}{'='*68}{W}\n")

        # Health
        print(f"{BLD}{C}  HEALTH CHECKS{W}")
        def mark(ok): return f"{G}● OK{W}" if ok else f"{R}● FAIL{W}"
        print(f"    Data freshness   {mark(self.checks.get('data_freshness'))}   "
              f"({self.checks.get('data_age_days','?')}d old)")
        print(f"    Database         {mark(self.checks.get('db_ok'))}")
        print(f"    Learning state   {mark(self.checks.get('learning_ok'))}   "
              f"({self.checks.get('learning_outcomes','?')} outcomes, "
              f"{self.checks.get('learning_arms','?')} arms)")
        risk_ok = self.checks.get('risk_ok', True)
        rmark = f"{G}● OK{W}" if risk_ok else f"{Y}● STUCK{W}"
        print(f"    Risk engine      {rmark}   "
              f"(cap ${self.checks.get('risk_capital','?')}, "
              f"DD {self.checks.get('risk_drawdown','?')}%, "
              f"halted={self.checks.get('risk_halted','?')})")
        amark = mark(self.checks.get('anomaly_scanned'))
        act = self.checks.get('anomaly_actionable', [])
        print(f"    Market watch     {amark}   "
              f"({self.checks.get('anomaly_flagged','?')} flagged, "
              f"{(G+str(len(act))+' actionable'+W) if act else '0 actionable'})")
        if act:
            print(f"                     {Y}→ {', '.join(act)}{W}")

        # Issues
        if self.issues:
            print(f"\n{BLD}{C}  ISSUES{W}")
            sev_col = {"CRIT": R, "STUCK": Y, "WARN": Y}
            for sev, m in self.issues:
                c = sev_col.get(sev, Y)
                print(f"    {c}[{sev}]{W} {m}")
        else:
            print(f"\n    {G}No issues detected.{W}")

        # Cadence
        print(f"\n{BLD}{C}  CADENCE{W}")
        can = self.can_run_today()
        print(f"    Last session: {C}{self.checks.get('last_session_date')}{W}   "
              f"Today: {C}{self.checks.get('today')}{W}")
        print(f"    Can run today: {(G+'YES — no session yet'+W) if can else (Y+'NO — already ran'+W)}")

        # Gates
        print(f"\n{BLD}{C}  GO-LIVE GATES{W}")
        rows, passed, total = self.gate_status()
        for label, v, tgt, cmp, ok in rows:
            icon = f"{G}✓{W}" if ok else f"{R}✗{W}"
            vs = "—" if v is None else (f"{v}")
            print(f"    {icon} {label:<34} {C}{vs:>7}{W}  (need {cmp} {tgt})")
        bar_col = G if passed == total else Y if passed >= total/2 else R
        print(f"\n    {bar_col}{passed}/{total} gates passed{W} — "
              f"{(G+'READY for real-money review'+W) if passed==total else (R+'NOT ready for real money'+W)}")

        print(f"\n{M}{'='*68}{W}")
        print(f"  {C}python3 core/supervisor.py --run{W}    run one guarded session (once/day)")
        print(f"  {C}python3 core/supervisor.py --heal{W}   reset a stuck circuit breaker")
        print(f"{M}{'='*68}{W}\n")

    def status_json(self):
        self.run_all_checks()
        rows, passed, total = self.gate_status()
        return {
            "timestamp": datetime.now().isoformat(),
            "checks": self.checks,
            "issues": [{"severity": s, "message": m} for s, m in self.issues],
            "gates": {label: {"value": v, "target": tgt, "pass": ok}
                      for label, v, tgt, cmp, ok in rows},
            "gates_passed": passed,
            "gates_total": total,
            "can_run_today": self.can_run_today(),
            "ready_for_real_money": passed == total,
        }


def main():
    args = sys.argv[1:]
    sup = SupervisorAgent()

    if "--json" in args:
        print(json.dumps(sup.status_json(), indent=2, default=float))
        return

    if "--heal" in args:
        sup.run_all_checks()
        if sup.heal_stuck_breaker():
            print(f"{G}  ✓ {sup.healed[-1]}{W}")
        else:
            print(f"{Y}  nothing to heal — breaker not stuck.{W}")
        return

    if "--run" in args:
        force = "--force" in args
        sup.status_report()
        sup.run_guarded_session(force=force)
        return

    # default: status report
    sup.status_report()


if __name__ == "__main__":
    main()
