"""
MIGRATE EXISTING TRADES TO DATABASE
=====================================
Imports all trades from paper_trades.json into the SQLite database.

Usage:
  python -m database.migrate
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from database.models import TradingDatabase


def migrate():
    """Import paper_trades.json into the database."""
    json_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "paper_trades.json"
    )

    if not os.path.exists(json_path):
        print(" [FAIL] paper_trades.json not found. Nothing to migrate.")
        return

    with open(json_path) as f:
        data = json.load(f)

    trades = data.get("trades", [])
    if not trades:
        print(" [WARN] No trades found in paper_trades.json.")
        return

    db = TradingDatabase()

    # Check if trades already exist
    existing = db.get_table_counts()
    if existing.get("trades", 0) > 0:
        print(f" [WARN] Database already has {existing['trades']} trades.")
        resp = input("  Overwrite? (y/N): ").strip().lower()
        if resp != "y":
            print("  Skipped.")
            return

    # Create a migration session
    initial_capital = data.get("initial", 500.0)
    final_capital = data.get("capital", initial_capital)
    session_id = db.start_session(
        starting_capital=initial_capital,
        notes="Migrated from paper_trades.json"
    )

    imported = 0
    for trade in trades:
        db.record_trade(trade, session_id=session_id)
        imported += 1
        status = trade.get("status", "OPEN")
        pnl = trade.get("net_pnl", 0) or 0
        icon = "[OK]" if pnl > 0 else "[FAIL]" if pnl < 0 else "[WAIT]"
        print(f"  {icon} {trade.get('trade_id', '?'):<20} "
              f"{trade.get('symbol', '?'):<12} "
              f"{status:<8} "
              f"P&L: ${pnl:+.4f}")

    # Close the migration session
    closed = [t for t in trades if t.get("status") == "CLOSED"]
    wins = [t for t in closed if (t.get("net_pnl", 0) or 0) > 0]
    total_pnl = sum(t.get("net_pnl", 0) or 0 for t in closed)

    db.end_session(session_id, final_capital, stats={
        "total_trades": len(closed),
        "wins": len(wins),
        "losses": len(closed) - len(wins),
        "total_pnl": round(total_pnl, 4),
        "win_rate": round(len(wins) / len(closed) * 100, 1) if closed else 0,
        "signals_found": len(trades),
    })

    # Also record today's snapshot
    db.record_daily_snapshot({
        "date": data.get("updated_at", "")[:10],
        "capital": final_capital,
        "total_pnl": round(total_pnl, 4),
        "daily_pnl": round(total_pnl, 4),
        "daily_return_pct": round((final_capital / initial_capital - 1) * 100, 2),
        "cumulative_return_pct": round((final_capital / initial_capital - 1) * 100, 2),
        "total_trades": len(closed),
        "daily_trades": len(closed),
        "open_positions": len([t for t in trades if t.get("status") == "OPEN"]),
        "win_rate": round(len(wins) / len(closed) * 100, 1) if closed else 0,
        "peak_capital": final_capital,
        "risk_status": "ACTIVE",
    })

    print(f"\n [OK] Migration complete!")
    print(f"     Imported: {imported} trades")
    print(f"     Session:  #{session_id}")
    print(f"     Capital:  ${initial_capital:.2f} → ${final_capital:.2f}")
    print(f"     P&L:      ${total_pnl:+.4f}")
    print(f"     Database: {db.db_path}\n")


if __name__ == "__main__":
    migrate()
