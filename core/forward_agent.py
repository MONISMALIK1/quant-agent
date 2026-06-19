"""
90-DAY FORWARD CAMPAIGN AGENT
=============================
An autonomous agent that runs the forward experiment to completion: one real
tick per calendar day for 90 days, then renders a final, honest verdict on
whether the strategy earned the right to real money.

It does NOT trade real money and it does NOT fake progress. It simply:
  1. Starts the clock on first run (campaign_start = today).
  2. Each day it's invoked, runs exactly ONE forward tick (the tracker's own
     cadence guard prevents double-counting).
  3. Tracks days elapsed / remaining and live progress toward the go-live gates.
  4. On day >= 90, finalizes a verdict:
        PROVEN      — forward t-stat >= 2.0, >= 30 closed trades, profitable
        NOT PROVEN  — otherwise (the honest, common outcome)

Designed to be launched once per day by cron/launchd (see --install-cron), or
run by hand. Running it many times in one day is harmless — only the first tick
of the day counts.

CLI:
  python3 core/forward_agent.py            # run today's tick + campaign status
  python3 core/forward_agent.py --status   # status only, no tick
  python3 core/forward_agent.py --start    # (re)start a fresh 90-day campaign
  python3 core/forward_agent.py --install-cron   # print the daily cron line
"""

import os
import sys
from datetime import date, datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.forward_tracker import ForwardTracker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG  = os.path.join(ROOT, "logs", "forward_agent.log")

W = "\033[0m"; G = "\033[92m"; R = "\033[91m"; Y = "\033[93m"
C = "\033[96m"; M = "\033[95m"; B = "\033[1m"

TARGET_DAYS    = 90
NEED_TRADES    = 30
NEED_TSTAT     = 2.0


class ForwardAgent:

    def __init__(self):
        self.tracker = ForwardTracker()

    # ---- campaign bookkeeping (persisted in forward_meta) ----
    def _start_date(self):
        v = self.tracker._meta_get("campaign_start")
        return date.fromisoformat(v) if v else None

    def start_campaign(self, restart=False):
        existing = self._start_date()
        if existing and not restart:
            return existing
        today = date.today()
        self.tracker._meta_set("campaign_start", today.isoformat())
        self.tracker._meta_set("campaign_active", "1")
        self.tracker._meta_set("campaign_complete", "0")
        return today

    def status(self):
        start = self._start_date()
        fs = self.tracker.forward_stats()
        if not start:
            return {"started": False, **fs}

        elapsed   = (date.today() - start).days + 1
        remaining = max(0, TARGET_DAYS - elapsed)
        target_end = start + timedelta(days=TARGET_DAYS - 1)

        closed = fs.get("closed", 0)
        tstat  = fs.get("t_stat")
        # The days GATE counts days a tick ACTUALLY ran (forward evidence), not
        # calendar elapsed — a missed day isn't observation. The campaign is
        # only "complete" once we've genuinely observed TARGET_DAYS of market.
        observed = fs.get("forward_days", 0)
        gates = {
            "days":   (observed >= TARGET_DAYS, observed, TARGET_DAYS),
            "trades": (closed >= NEED_TRADES, closed, NEED_TRADES),
            "tstat":  ((tstat or 0) >= NEED_TSTAT, tstat, NEED_TSTAT),
        }
        complete = observed >= TARGET_DAYS
        verdict = None
        if complete:
            profitable = fs.get("total_pnl", 0) > 0
            proven = (gates["trades"][0] and gates["tstat"][0] and profitable)
            verdict = "PROVEN" if proven else "NOT PROVEN"

        return {
            "started": True, "start": start.isoformat(),
            "target_end": target_end.isoformat(),
            "elapsed": elapsed, "remaining": remaining,
            "complete": complete, "verdict": verdict,
            "gates": gates, **fs,
        }

    def run_tick(self, force=False):
        """Run one daily tick. Auto-starts the campaign on first run."""
        self.start_campaign()
        res = self.tracker.tick(force=force)
        self._log(res)
        # finalize if we've crossed the finish line
        s = self.status()
        if s.get("complete") and self.tracker._meta_get("campaign_complete") != "1":
            self.tracker._meta_set("campaign_active", "0")
            self.tracker._meta_set("campaign_complete", "1")
            self.tracker._meta_set("final_verdict", s.get("verdict") or "NOT PROVEN")
        return res

    def _log(self, res):
        try:
            os.makedirs(os.path.dirname(LOG), exist_ok=True)
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if res.get("skipped"):
                line = f"{stamp}  SKIP  {res.get('reason')}"
            else:
                o = ",".join(f"{x['symbol']}/{x['direction']}" for x in res.get("opened", [])) or "-"
                c = ",".join(f"{x['symbol']}/{x['reason']}" for x in res.get("closed", [])) or "-"
                line = f"{stamp}  TICK {res.get('date')}  opened[{o}]  closed[{c}]"
            with open(LOG, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass

    # ---- reporting ----
    def report(self):
        s = self.status()
        print(f"\n{M}{'='*70}{W}")
        print(f"{B}  90-DAY FORWARD CAMPAIGN AGENT{W}")
        print(f"{M}{'='*70}{W}\n")
        if not s["started"]:
            print(f"  {Y}Campaign not started. Run the agent to begin the clock.{W}\n")
            return

        bar_len = 40
        filled = int(bar_len * min(1.0, s["elapsed"] / TARGET_DAYS))
        bar = G + "█"*filled + W + "░"*(bar_len-filled)
        print(f"  {B}Day {s['elapsed']} of {TARGET_DAYS}{W}   "
              f"({s['remaining']} remaining, ends {C}{s['target_end']}{W})")
        print(f"  [{bar}] {s['elapsed']/TARGET_DAYS*100:.0f}%\n")

        cap_col = G if s.get("capital", 0) >= s.get("start_capital", 0) else R
        print(f"  {B}Capital{W}  ${s.get('start_capital',0):.2f} → "
              f"{cap_col}${s.get('capital',0):.2f}{W}  ({s.get('ret_pct',0):+.2f}%)")
        print(f"  {B}Trades{W}   {G}{s.get('open',0)} open{W}, "
              f"{s.get('closed',0)} closed"
              + (f"  (win {s['win_rate']:.0f}%)" if s.get("closed") else ""))

        print(f"\n  {B}GATE PROGRESS{W}")
        for label, key in [("Forward days", "days"), ("Closed trades", "trades"),
                           ("Forward t-stat", "tstat")]:
            ok, val, need = s["gates"][key]
            icon = f"{G}✓{W}" if ok else f"{R}✗{W}"
            shown = "—" if val is None else val
            print(f"    {icon} {label:<16}{C}{str(shown):>6}{W} / {need}")

        if s["complete"]:
            vc = G if s["verdict"] == "PROVEN" else R
            print(f"\n  {B}CAMPAIGN COMPLETE — VERDICT: {vc}{s['verdict']}{W}")
            if s["verdict"] == "PROVEN":
                print(f"  {G}The strategy showed a real, significant forward edge.{W}")
                print(f"  Next: wire small real execution and scale cautiously.")
            else:
                print(f"  {Y}The forward edge did not reach significance. The honest{W}")
                print(f"  {Y}move is to improve/replace the signal — not deploy capital.{W}")
        else:
            print(f"\n  {C}Campaign running.{W} Tick once per day: "
                  f"{C}python3 core/forward_agent.py{W}")
        print(f"\n{M}{'='*70}{W}\n")


def main():
    args = set(sys.argv[1:])
    agent = ForwardAgent()

    if "--install-cron" in args:
        py = sys.executable or "python3"
        line = (f"0 9 * * * cd {ROOT} && {py} core/forward_agent.py "
                f">> {LOG} 2>&1")
        print("\nAdd this line to your crontab to run the agent daily at 9am:")
        print(f"\n  {line}\n")
        print("Install it with:")
        print(f'  ( crontab -l 2>/dev/null; echo "{line}" ) | crontab -\n')
        print("Remove later with:  crontab -e   (delete the line)\n")
        return

    if "--start" in args:
        d = agent.start_campaign(restart=True)
        print(f"\n  {G}Fresh 90-day campaign started {d.isoformat()}.{W}")
        agent.report()
        return

    if "--status" in args:
        agent.report()
        return

    # default: run today's tick, then show status
    res = agent.run_tick(force=("--force" in args))
    if res.get("skipped"):
        print(f"\n  {Y}⏸ {res['reason']}{W} — campaign clock unaffected.")
    else:
        opened = res.get("opened", [])
        closed = res.get("closed", [])
        print(f"\n  {G}✓ Tick {res.get('date')}{W}: "
              f"{len(opened)} opened, {len(closed)} closed")
    agent.report()


if __name__ == "__main__":
    main()
