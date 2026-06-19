"""
DATABASE QUERY CLI
====================
Quick command-line tool to query the paper trading database.

Usage:
  python -m database.query                → Full summary
  python -m database.query trades         → All trades
  python -m database.query strategy       → Strategy breakdown
  python -m database.query symbols        → Symbol breakdown
  python -m database.query equity         → Equity curve
  python -m database.query sessions       → Session history
  python -m database.query streaks        → Win/loss streaks
  python -m database.query signals        → Signal stats
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from database.models import TradingDatabase

W  = "\033[0m";  G  = "\033[92m";  R  = "\033[91m"
Y  = "\033[93m";  C  = "\033[96m";  M  = "\033[95m"; BLD = "\033[1m"

def sep(n=64):
    print(f"{Y}{'-'*n}{W}")

def main():
    db = TradingDatabase()
    args = sys.argv[1:]
    cmd = args[0] if args else "summary"

    if cmd == "summary":
        db.print_summary()

    elif cmd == "trades":
        trades = db.get_all_trades(limit=50)
        if not trades:
            print(f"\n  {Y}No trades in database.{W}\n")
            return
        print(f"\n {BLD}{M} ALL TRADES{W}")
        sep()
        print(f"  {'#':<3} {'ID':<20} {'Symbol':<12} {'Type':<15} "
              f"{'Dir':<8} {'Status':<8} {'P&L':>10} {'Ret%':>7}")
        sep()
        for i, t in enumerate(trades, 1):
            pnl = t.get("net_pnl") or 0
            pct = t.get("pnl_pct") or 0
            pc = G if pnl > 0 else R if pnl < 0 else Y
            sc = G if t["status"] == "CLOSED" else C
            print(f"  {C}{i:<3}{W} {C}{t['trade_id']:<20}{W} "
                  f"{Y}{t['symbol']:<12}{W} "
                  f"{M}{t['trade_type']:<15}{W} "
                  f"{G if t['direction'] in ('LONG','LONG_PERP') else R}"
                  f"{t['direction']:<8}{W} "
                  f"{sc}{t['status']:<8}{W} "
                  f"{pc}${pnl:>+9.4f}{W} "
                  f"{pc}{pct:>+6.2f}%{W}")
        sep()
        print(f"  Total: {C}{len(trades)}{W} trades\n")

    elif cmd == "strategy":
        breakdown = db.get_strategy_breakdown()
        if not breakdown:
            print(f"\n  {Y}No closed trades yet.{W}\n")
            return
        print(f"\n {BLD}{M} STRATEGY BREAKDOWN{W}")
        sep()
        print(f"  {'Strategy':<18} {'Trades':>7} {'Wins':>6} "
              f"{'Win%':>7} {'Total P&L':>11} {'Avg P&L%':>9}")
        sep()
        for s in breakdown:
            pc = G if s["total_pnl"] > 0 else R
            wr = s.get("win_rate", 0)
            wc = G if wr >= 60 else Y if wr >= 50 else R
            print(f"  {C}{s['strategy']:<18}{W} "
                  f"{Y}{s['trades']:>7}{W} "
                  f"{G}{s['wins']:>6}{W} "
                  f"{wc}{wr:>6.1f}%{W} "
                  f"{pc}${s['total_pnl']:>+10.4f}{W} "
                  f"{pc}{s.get('avg_pnl_pct', 0):>+8.2f}%{W}")
        sep()

    elif cmd == "symbols":
        breakdown = db.get_symbol_breakdown()
        if not breakdown:
            print(f"\n  {Y}No closed trades yet.{W}\n")
            return
        print(f"\n {BLD}{M} SYMBOL BREAKDOWN{W}")
        sep()
        print(f"  {'Symbol':<14} {'Trades':>7} {'Wins':>6} "
              f"{'Total P&L':>11} {'Avg Ret%':>9} {'Volume':>10}")
        sep()
        for s in breakdown:
            pc = G if s["total_pnl"] > 0 else R
            print(f"  {C}{s['symbol']:<14}{W} "
                  f"{Y}{s['trades']:>7}{W} "
                  f"{G}{s['wins']:>6}{W} "
                  f"{pc}${s['total_pnl']:>+10.4f}{W} "
                  f"{pc}{s.get('avg_pnl_pct', 0):>+8.2f}%{W} "
                  f"{Y}${s.get('total_volume', 0):>9,.2f}{W}")
        sep()

    elif cmd == "equity":
        curve = db.get_equity_curve()
        if not curve:
            print(f"\n  {Y}No closed trades to plot.{W}\n")
            return
        print(f"\n {BLD}{M} EQUITY CURVE{W}")
        sep()
        print(f"  {'#':<3} {'Symbol':<12} {'Strategy':<15} "
              f"{'P&L':>10} {'Capital':>10} {'Result':<6}")
        sep()
        for i, t in enumerate(curve, 1):
            pnl = t.get("net_pnl") or 0
            cap = t.get("capital_after") or 0
            pc = G if pnl > 0 else R
            tag = f"{G}TP{W}" if t.get("close_reason") == "TAKE_PROFIT" else f"{R}SL{W}"
            print(f"  {C}{i:<3}{W} {Y}{t['symbol']:<12}{W} "
                  f"{M}{t['trade_type']:<15}{W} "
                  f"{pc}${pnl:>+9.4f}{W} "
                  f"{C}${cap:>9.2f}{W} "
                  f"[{tag}]")
        sep()

    elif cmd == "sessions":
        sessions = db.get_recent_sessions()
        if not sessions:
            print(f"\n  {Y}No sessions recorded.{W}\n")
            return
        print(f"\n {BLD}{M} TRADING SESSIONS{W}")
        sep()
        for s in sessions:
            pnl = s.get("total_pnl") or 0
            pc = G if pnl >= 0 else R
            sc = G if s["status"] == "COMPLETED" else Y
            print(f"  Session #{C}{s['id']}{W}  "
                  f"{sc}{s['status']}{W}")
            print(f"    Start:    {C}{s['start_time']}{W}")
            print(f"    Capital:  {Y}${s['starting_capital']:.2f}{W} → "
                  f"{pc}${s.get('ending_capital') or s['starting_capital']:.2f}{W}")
            print(f"    Trades:   {C}{s.get('total_trades', 0)}{W}  "
                  f"({G}{s.get('wins', 0)}W{W}/{R}{s.get('losses', 0)}L{W})")
            print(f"    P&L:      {pc}${pnl:+.4f}{W}")
            if s.get("notes"):
                print(f"    Notes:    {Y}{s['notes']}{W}")
            print()
        sep()

    elif cmd == "streaks":
        streaks = db.get_win_streak()
        print(f"\n {BLD}{M} WIN/LOSS STREAKS{W}")
        sep()
        cs = streaks.get("current_streak", 0)
        cs_c = G if cs > 0 else R if cs < 0 else Y
        print(f"  Current Streak:    {cs_c}{'+' if cs > 0 else ''}{cs}{W}")
        print(f"  Max Win Streak:    {G}{streaks.get('max_win_streak', 0)}{W}")
        print(f"  Max Loss Streak:   {R}{streaks.get('max_loss_streak', 0)}{W}")
        sep()

    elif cmd == "signals":
        stats = db.get_signal_stats()
        print(f"\n {BLD}{M} SIGNAL STATS{W}")
        sep()
        print(f"  Total Signals:   {C}{stats.get('total_signals', 0)}{W}")
        print(f"  Traded:          {G}{stats.get('traded', 0)}{W}")
        print(f"  Skipped:         {Y}{stats.get('skipped', 0)}{W}")
        print(f"  Avg Edge:        {C}{stats.get('avg_edge') or 0:.4f}{W}")
        print(f"  Avg Win Prob:    {C}{stats.get('avg_win_prob') or 0:.2%}{W}")
        print(f"  Avg EV:          {C}{stats.get('avg_ev') or 0:.4f}{W}")
        sep()

    elif cmd == "sharpe":
        from core.sharpe_tracker import SharpeTracker
        SharpeTracker().print_report()

    else:
        print(f"\n  {Y}Unknown command: {cmd}{W}")
        print(f"  Available: summary, trades, strategy, symbols, "
              f"equity, sessions, streaks, signals, sharpe\n")


if __name__ == "__main__":
    main()
