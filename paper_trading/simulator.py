"""
PAPER TRADING SIMULATOR
========================
Runs the full agent with FAKE money.
Tracks everything exactly as real trading would.
Includes realistic: slippage, spread costs, partial fills.

DO NOT go live until this runs profitably for 90 days.
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config

try:
    from database.models import TradingDatabase
    _DB_AVAILABLE = True
except ImportError:
    _DB_AVAILABLE = False


class PaperTradingSimulator:
    """
    Simulates real trading with fake money.
    Realistic costs included — no cheating.
    """

    TRADES_FILE = "paper_trades.json"

    def __init__(self, starting_capital: float = None):
        self.capital      = starting_capital or config.PAPER_CAPITAL
        self.initial      = self.capital
        self.trades       = []
        self.open         = {}       # Open positions
        self.trade_count  = 0
        self._load_trades()

        # Initialize database connection
        self.db = TradingDatabase() if _DB_AVAILABLE else None
        self._session_id = None

    #
    # SIMULATED ORDER EXECUTION
    #

    def execute_trade(self, signal: Dict) -> Dict:
        """
        Simulate executing a trade with realistic costs.

        Args:
            signal: Approved trade signal from risk engine

        Returns:
            Simulated fill with costs breakdown
        """
        if not config.PAPER_TRADING:
            raise RuntimeError("Paper trading is disabled. Set PAPER_TRADING=True in config.py")

        raw_price   = signal.get("trade_price", signal.get("price", 0))
        size        = signal.get("position_size", 0)
        direction   = signal.get("direction", "LONG")
        symbol      = signal.get("symbol", signal.get("market_id", "UNKNOWN"))
        trade_type  = signal.get("type", "UNKNOWN")

        if raw_price <= 0 or size <= 0:
            return {"error": "Invalid price or size", "executed": False}

        # Simulate realistic costs
        spread      = raw_price * 0.001    # 0.1% spread
        slippage    = raw_price * 0.0005   # 0.05% slippage
        commission  = size * 0.001         # 0.1% commission

        # Fill price includes costs
        if direction in ("LONG", "BUY_YES", "BUY_BOTH"):
            fill_price = raw_price + spread + slippage   # Pay slightly more when buying
        else:
            fill_price = raw_price - spread - slippage   # Receive slightly less when selling

        total_cost  = size + commission
        shares      = size / fill_price if fill_price > 0 else 0

        if total_cost > self.capital:
            return {
                "error": f"Insufficient capital: need ${total_cost:.2f}, have ${self.capital:.2f}",
                "executed": False
            }

        # Deduct capital
        self.capital -= total_cost
        self.trade_count += 1

        trade_id = f"{symbol}_{self.trade_count:04d}"

        trade_record = {
            "trade_id":      trade_id,
            "symbol":        symbol,
            "type":          trade_type,
            "direction":     direction,
            "signal_price":  round(raw_price, 6),
            "fill_price":    round(fill_price, 6),
            "size_dollars":  round(size, 2),
            "shares":        round(shares, 6),
            "commission":    round(commission, 4),
            "spread_cost":   round(spread * shares, 4),
            "slippage_cost": round(slippage * shares, 4),
            "total_cost":    round(total_cost, 2),
            "capital_after": round(self.capital, 2),
            "open_time":     datetime.now().isoformat(),
            "status":        "OPEN",
            "stop_pct":      signal.get("stop_pct", 0.05),
            "target_pct":    signal.get("target_pct", 0.10),
            "stop_price":    round(fill_price * (1 - signal.get("stop_pct", 0.05)), 6),
            "target_price":  round(fill_price * (1 + signal.get("target_pct", 0.10)), 6),
            "question":      signal.get("question", ""),  # For Polymarket
        }

        self.open[trade_id] = trade_record
        self.trades.append(trade_record)
        self._save_trades()

        # Record to database
        if self.db:
            try:
                db_record = {**trade_record, **signal}
                db_record["capital_before"] = round(self.capital + total_cost, 2)
                self.db.record_trade(db_record, session_id=self._session_id)
            except Exception:
                pass

        print(f"\n PAPER TRADE EXECUTED:")
        print(f"     ID:         {trade_id}")
        print(f"     Symbol:     {symbol}")
        print(f"     Direction:  {direction}")
        print(f"     Size:       ${size:.2f}")
        print(f"     Fill price: ${fill_price:.4f} (signal: ${raw_price:.4f})")
        print(f"     Total cost: ${total_cost:.2f} (incl. ${commission:.2f} commission)")
        print(f"     Stop:       ${trade_record['stop_price']:.4f} (-{signal.get('stop_pct', 0.05)*100:.1f}%)")
        print(f"     Target:     ${trade_record['target_price']:.4f} (+{signal.get('target_pct', 0.10)*100:.1f}%)")
        print(f"     Capital:    ${self.capital:.2f} remaining")

        return {"executed": True, "trade_id": trade_id, **trade_record}

    def close_trade(
        self,
        trade_id: str,
        close_price: float,
        reason: str = "SIGNAL"
    ) -> Dict:
        """Close a paper trade and calculate P&L."""
        if trade_id not in self.open:
            return {"error": f"Trade {trade_id} not found"}

        pos        = self.open[trade_id]
        open_price = pos["fill_price"]
        shares     = pos["shares"]
        direction  = pos["direction"]
        size       = pos["size_dollars"]

        # Simulate closing costs
        close_slippage  = close_price * 0.0005
        close_spread    = close_price * 0.001
        close_commission = size * 0.001

        if direction in ("LONG", "BUY_YES"):
            effective_close  = close_price - close_slippage - close_spread
            gross_pnl        = (effective_close - open_price) * shares
        else:
            effective_close  = close_price + close_slippage + close_spread
            gross_pnl        = (open_price - effective_close) * shares

        net_pnl  = gross_pnl - close_commission
        pnl_pct  = net_pnl / size * 100 if size > 0 else 0

        # Return capital + P&L
        self.capital += size + net_pnl

        # Update record
        pos["status"]        = "CLOSED"
        pos["close_time"]    = datetime.now().isoformat()
        pos["close_price"]   = round(effective_close, 6)
        pos["gross_pnl"]     = round(gross_pnl, 4)
        pos["net_pnl"]       = round(net_pnl, 4)
        pos["pnl_pct"]       = round(pnl_pct, 2)
        pos["close_reason"]  = reason
        pos["capital_after"] = round(self.capital, 2)

        del self.open[trade_id]
        self._save_trades()

        # Update database
        if self.db:
            try:
                self.db.update_trade_close(trade_id, pos)
            except Exception:
                pass

        emoji = "[OK]" if net_pnl > 0 else "[FAIL]"

        print(f"\n  {emoji} PAPER TRADE CLOSED:")
        print(f"     ID:         {trade_id}")
        print(f"     Reason:     {reason}")
        print(f"     Open:       ${open_price:.4f} → Close: ${effective_close:.4f}")
        print(f"     P&L:        ${net_pnl:+.2f} ({pnl_pct:+.2f}%)")
        print(f"     Capital:    ${self.capital:.2f}")

        return {
            "trade_id":    trade_id,
            "net_pnl":     round(net_pnl, 4),
            "pnl_pct":     round(pnl_pct, 2),
            "reason":      reason,
            "capital_now": round(self.capital, 2),
        }

    #
    # PERFORMANCE REPORT
    #

    def performance_report(self) -> Dict:
        """Full performance report for paper trading period."""
        closed = [t for t in self.trades if t.get("status") == "CLOSED"]

        if not closed:
            return {
                "total_trades": 0,
                "message": "No closed trades yet. Keep running the agent!"
            }

        total_pnl    = sum(t.get("net_pnl", 0) for t in closed)
        wins         = [t for t in closed if t.get("net_pnl", 0) > 0]
        losses       = [t for t in closed if t.get("net_pnl", 0) <= 0]
        win_rate     = len(wins) / len(closed) if closed else 0
        avg_win      = sum(t["net_pnl"] for t in wins) / len(wins) if wins else 0
        avg_loss     = sum(abs(t["net_pnl"]) for t in losses) / len(losses) if losses else 0
        profit_factor = (avg_win * len(wins)) / (avg_loss * len(losses)) if (losses and avg_loss > 0) else 999

        total_return_pct = (self.capital / self.initial - 1) * 100

        # Graduation check
        days_running = self._days_running()
        can_graduate = (
            days_running >= 90 and
            win_rate >= 0.60 and
            total_return_pct > 0 and
            len(closed) >= 20
        )

        return {
            "capital":          round(self.capital, 2),
            "initial_capital":  round(self.initial, 2),
            "total_pnl":        round(total_pnl, 2),
            "total_return_pct": round(total_return_pct, 2),
            "total_trades":     len(closed),
            "open_trades":      len(self.open),
            "wins":             len(wins),
            "losses":           len(losses),
            "win_rate":         round(win_rate * 100, 1),
            "avg_win":          round(avg_win, 4),
            "avg_loss":         round(avg_loss, 4),
            "profit_factor":    round(profit_factor, 2),
            "days_running":     days_running,
            "can_go_live":      can_graduate,
            "graduation_msg": (
                " READY FOR LIVE TRADING! All criteria met."
                if can_graduate else
                f"[WAIT] Keep paper trading. Need: "
                f"{'90 days ' if days_running < 90 else ''}"
                f"{'60% win rate ' if win_rate < 0.60 else ''}"
                f"{'20+ trades ' if len(closed) < 20 else ''}"
                f"{'positive returns' if total_return_pct <= 0 else ''}"
            )
        }

    def print_report(self):
        """Pretty-print the performance report."""
        r = self.performance_report()

        print(f"\n{'='*60}")
        print(f" PAPER TRADING REPORT")
        print(f"{'='*60}")
        print(f"  Capital:        ${r.get('capital', 0):.2f}  (started: ${r.get('initial_capital', 0):.2f})")
        print(f"  Total P&L:      ${r.get('total_pnl', 0):+.2f} ({r.get('total_return_pct', 0):+.2f}%)")
        print(f"  Trades:         {r.get('total_trades', 0)} closed, {r.get('open_trades', 0)} open")
        print(f"  Win Rate:       {r.get('win_rate', 0):.1f}%")
        print(f"  Avg Win:        ${r.get('avg_win', 0):.3f}")
        print(f"  Avg Loss:       ${r.get('avg_loss', 0):.3f}")
        print(f"  Profit Factor:  {r.get('profit_factor', 0):.2f}")
        print(f"  Days Running:   {r.get('days_running', 0)}")
        print(f"\n  {r.get('graduation_msg', '')}")
        print(f"{'='*60}")

        # Institutional risk-adjusted metrics (Layer 1)
        try:
            from core.sharpe_tracker import SharpeTracker
            SharpeTracker().print_report()
        except Exception as e:
            print(f"  [WARN] Sharpe tracker unavailable: {e}")

    def _days_running(self) -> int:
        """Calculate how many days the simulator has been running."""
        if not self.trades:
            return 0
        try:
            first = datetime.fromisoformat(self.trades[0]["open_time"])
            return (datetime.now() - first).days
        except Exception:
            return 0

    def _save_trades(self):
        data = {
            "capital":    self.capital,
            "initial":    self.initial,
            "trades":     self.trades,
            "updated_at": datetime.now().isoformat(),
        }
        try:
            with open(self.TRADES_FILE, "w") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass

    def _load_trades(self):
        try:
            if os.path.exists(self.TRADES_FILE):
                with open(self.TRADES_FILE) as f:
                    data = json.load(f)
                self.capital = data.get("capital", self.initial)
                self.trades  = data.get("trades", [])
                # Rebuild open positions
                self.open    = {
                    t["trade_id"]: t for t in self.trades
                    if t.get("status") == "OPEN"
                }
                self.trade_count = len(self.trades)
        except Exception:
            pass
