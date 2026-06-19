"""
TRADING DATABASE — SQLite Backend
===================================
Stores every paper trade, session, daily snapshot, and signal
in a structured, queryable SQLite database.

Tables:
  - trades:          Every individual trade (open + closed)
  - sessions:        Each paper trading session run
  - daily_snapshots: End-of-day portfolio state
  - signals:         All signals generated (traded or not)

Usage:
  from database import TradingDatabase
  db = TradingDatabase()
  db.record_trade({...})
  db.get_trade_history()
"""

import sqlite3
import os
import json
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Tuple


DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "quant_agent.db")


class TradingDatabase:
    """
    SQLite database for all paper trading data.
    Thread-safe with connection-per-call pattern.
    """

    def __init__(self, db_path: str = None):
        self.db_path = db_path or DB_PATH
        self._init_db()

    #
    #  SCHEMA SETUP
    #

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self):
        """Create all tables if they don't exist."""
        conn = self._connect()
        try:
            conn.executescript("""
                -- TRADES TABLE
                CREATE TABLE IF NOT EXISTS trades (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    trade_id        TEXT    UNIQUE NOT NULL,
                    session_id      INTEGER,
                    symbol          TEXT    NOT NULL,
                    trade_type      TEXT    NOT NULL,
                    direction       TEXT    NOT NULL,
                    status          TEXT    NOT NULL DEFAULT 'OPEN',

                    -- Prices
                    signal_price    REAL,
                    fill_price      REAL    NOT NULL,
                    close_price     REAL,
                    stop_price      REAL,
                    target_price    REAL,

                    -- Sizing
                    size_dollars    REAL    NOT NULL,
                    shares          REAL,
                    stop_pct        REAL,
                    target_pct      REAL,

                    -- Costs
                    commission      REAL    DEFAULT 0,
                    spread_cost     REAL    DEFAULT 0,
                    slippage_cost   REAL    DEFAULT 0,
                    total_cost      REAL    DEFAULT 0,

                    -- P&L (populated on close)
                    gross_pnl       REAL,
                    net_pnl         REAL,
                    pnl_pct         REAL,
                    close_reason    TEXT,

                    -- Capital tracking
                    capital_before  REAL,
                    capital_after   REAL,

                    -- Signal metadata
                    win_prob        REAL,
                    edge            REAL,
                    expected_value  REAL,
                    kelly_fraction  REAL,
                    zscore          REAL,
                    hurst           REAL,
                    annual_vol      REAL,
                    atr_pct         REAL,
                    strength        TEXT,

                    -- Timestamps
                    open_time       TEXT    NOT NULL,
                    close_time      TEXT,
                    created_at      TEXT    DEFAULT (datetime('now')),

                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );

                -- SESSIONS TABLE
                CREATE TABLE IF NOT EXISTS sessions (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    start_time      TEXT    NOT NULL,
                    end_time        TEXT,
                    starting_capital REAL   NOT NULL,
                    ending_capital  REAL,
                    total_trades    INTEGER DEFAULT 0,
                    wins            INTEGER DEFAULT 0,
                    losses          INTEGER DEFAULT 0,
                    total_pnl       REAL    DEFAULT 0,
                    win_rate        REAL,
                    profit_factor   REAL,
                    sharpe_ratio    REAL,
                    max_drawdown    REAL,
                    signals_found   INTEGER DEFAULT 0,
                    status          TEXT    DEFAULT 'RUNNING',
                    notes           TEXT,
                    created_at      TEXT    DEFAULT (datetime('now'))
                );

                -- DAILY SNAPSHOTS
                CREATE TABLE IF NOT EXISTS daily_snapshots (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    snapshot_date   TEXT    UNIQUE NOT NULL,
                    capital         REAL    NOT NULL,
                    total_pnl       REAL    DEFAULT 0,
                    daily_pnl       REAL    DEFAULT 0,
                    daily_return_pct REAL   DEFAULT 0,
                    cumulative_return_pct REAL DEFAULT 0,
                    total_trades    INTEGER DEFAULT 0,
                    daily_trades    INTEGER DEFAULT 0,
                    open_positions  INTEGER DEFAULT 0,
                    win_rate        REAL,
                    drawdown_pct    REAL    DEFAULT 0,
                    peak_capital    REAL,
                    risk_status     TEXT,
                    created_at      TEXT    DEFAULT (datetime('now'))
                );

                -- SIGNALS TABLE
                CREATE TABLE IF NOT EXISTS signals (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id      INTEGER,
                    symbol          TEXT    NOT NULL,
                    signal_type     TEXT    NOT NULL,
                    direction       TEXT,
                    strength        TEXT,
                    price           REAL,
                    zscore          REAL,
                    hurst           REAL,
                    annual_vol      REAL,
                    atr_pct         REAL,
                    win_prob        REAL,
                    edge            REAL,
                    expected_value  REAL,
                    kelly_fraction  REAL,
                    position_size   REAL,
                    ev_verdict      TEXT,
                    was_traded      INTEGER DEFAULT 0,
                    trade_id        TEXT,
                    created_at      TEXT    DEFAULT (datetime('now')),

                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );

                -- INDEXES
                CREATE INDEX IF NOT EXISTS idx_trades_symbol    ON trades(symbol);
                CREATE INDEX IF NOT EXISTS idx_trades_type      ON trades(trade_type);
                CREATE INDEX IF NOT EXISTS idx_trades_status    ON trades(status);
                CREATE INDEX IF NOT EXISTS idx_trades_open_time ON trades(open_time);
                CREATE INDEX IF NOT EXISTS idx_trades_pnl       ON trades(net_pnl);
                CREATE INDEX IF NOT EXISTS idx_signals_symbol   ON signals(symbol);
                CREATE INDEX IF NOT EXISTS idx_daily_date       ON daily_snapshots(snapshot_date);
            """)
            conn.commit()
        finally:
            conn.close()

    #
    #  TRADE RECORDING
    #

    def record_trade(self, trade: Dict, session_id: int = None) -> int:
        """
        Insert a trade record into the database.
        Works for both open and closed trades.
        Returns the database row ID.
        """
        conn = self._connect()
        try:
            cursor = conn.execute("""
                INSERT OR REPLACE INTO trades (
                    trade_id, session_id, symbol, trade_type, direction, status,
                    signal_price, fill_price, close_price, stop_price, target_price,
                    size_dollars, shares, stop_pct, target_pct,
                    commission, spread_cost, slippage_cost, total_cost,
                    gross_pnl, net_pnl, pnl_pct, close_reason,
                    capital_before, capital_after,
                    win_prob, edge, expected_value, kelly_fraction,
                    zscore, hurst, annual_vol, atr_pct, strength,
                    open_time, close_time
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?
                )
            """, (
                trade.get("trade_id"),
                session_id,
                trade.get("symbol", "UNKNOWN"),
                trade.get("type", trade.get("trade_type", "UNKNOWN")),
                trade.get("direction", "UNKNOWN"),
                trade.get("status", "OPEN"),
                trade.get("signal_price"),
                trade.get("fill_price", 0),
                trade.get("close_price"),
                trade.get("stop_price"),
                trade.get("target_price"),
                trade.get("size_dollars", trade.get("position_size", 0)),
                trade.get("shares"),
                trade.get("stop_pct"),
                trade.get("target_pct"),
                trade.get("commission", 0),
                trade.get("spread_cost", 0),
                trade.get("slippage_cost", 0),
                trade.get("total_cost", 0),
                trade.get("gross_pnl"),
                trade.get("net_pnl"),
                trade.get("pnl_pct"),
                trade.get("close_reason"),
                trade.get("capital_before"),
                trade.get("capital_after"),
                trade.get("win_prob"),
                trade.get("edge"),
                trade.get("ev", trade.get("expected_value")),
                trade.get("kelly", trade.get("kelly_fraction")),
                trade.get("zscore"),
                trade.get("hurst"),
                trade.get("annual_vol"),
                trade.get("atr_pct"),
                trade.get("strength"),
                trade.get("open_time", datetime.now().isoformat()),
                trade.get("close_time"),
            ))
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def update_trade_close(self, trade_id: str, close_data: Dict):
        """Update a trade record when it's closed."""
        conn = self._connect()
        try:
            conn.execute("""
                UPDATE trades SET
                    status       = 'CLOSED',
                    close_price  = ?,
                    close_time   = ?,
                    gross_pnl    = ?,
                    net_pnl      = ?,
                    pnl_pct      = ?,
                    close_reason = ?,
                    capital_after = ?
                WHERE trade_id = ?
            """, (
                close_data.get("close_price"),
                close_data.get("close_time", datetime.now().isoformat()),
                close_data.get("gross_pnl"),
                close_data.get("net_pnl"),
                close_data.get("pnl_pct"),
                close_data.get("close_reason", close_data.get("reason")),
                close_data.get("capital_after", close_data.get("capital_now")),
                trade_id,
            ))
            conn.commit()
        finally:
            conn.close()

    #
    #  SESSION TRACKING
    #

    def start_session(self, starting_capital: float, notes: str = "") -> int:
        """Create a new trading session. Returns session ID."""
        conn = self._connect()
        try:
            cursor = conn.execute("""
                INSERT INTO sessions (start_time, starting_capital, notes)
                VALUES (?, ?, ?)
            """, (datetime.now().isoformat(), starting_capital, notes))
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def end_session(self, session_id: int, ending_capital: float,
                    stats: Dict = None):
        """Close a trading session with final stats."""
        stats = stats or {}
        conn = self._connect()
        try:
            conn.execute("""
                UPDATE sessions SET
                    end_time        = ?,
                    ending_capital  = ?,
                    total_trades    = ?,
                    wins            = ?,
                    losses          = ?,
                    total_pnl       = ?,
                    win_rate        = ?,
                    profit_factor   = ?,
                    sharpe_ratio    = ?,
                    max_drawdown    = ?,
                    signals_found   = ?,
                    status          = 'COMPLETED'
                WHERE id = ?
            """, (
                datetime.now().isoformat(),
                ending_capital,
                stats.get("total_trades", 0),
                stats.get("wins", 0),
                stats.get("losses", 0),
                stats.get("total_pnl", 0),
                stats.get("win_rate"),
                stats.get("profit_factor"),
                stats.get("sharpe_ratio"),
                stats.get("max_drawdown"),
                stats.get("signals_found", 0),
                session_id,
            ))
            conn.commit()
        finally:
            conn.close()

    #
    #  DAILY SNAPSHOTS
    #

    def record_daily_snapshot(self, snapshot: Dict):
        """Record end-of-day portfolio state."""
        conn = self._connect()
        try:
            conn.execute("""
                INSERT OR REPLACE INTO daily_snapshots (
                    snapshot_date, capital, total_pnl, daily_pnl,
                    daily_return_pct, cumulative_return_pct,
                    total_trades, daily_trades, open_positions,
                    win_rate, drawdown_pct, peak_capital, risk_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                snapshot.get("date", date.today().isoformat()),
                snapshot.get("capital", 0),
                snapshot.get("total_pnl", 0),
                snapshot.get("daily_pnl", 0),
                snapshot.get("daily_return_pct", 0),
                snapshot.get("cumulative_return_pct", 0),
                snapshot.get("total_trades", 0),
                snapshot.get("daily_trades", 0),
                snapshot.get("open_positions", 0),
                snapshot.get("win_rate"),
                snapshot.get("drawdown_pct", 0),
                snapshot.get("peak_capital"),
                snapshot.get("risk_status", "ACTIVE"),
            ))
            conn.commit()
        finally:
            conn.close()

    #
    #  SIGNAL RECORDING
    #

    def record_signal(self, signal: Dict, session_id: int = None,
                      was_traded: bool = False, trade_id: str = None) -> int:
        """Record a signal (whether it was traded or not)."""
        conn = self._connect()
        try:
            cursor = conn.execute("""
                INSERT INTO signals (
                    session_id, symbol, signal_type, direction, strength,
                    price, zscore, hurst, annual_vol, atr_pct,
                    win_prob, edge, expected_value, kelly_fraction,
                    position_size, ev_verdict, was_traded, trade_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session_id,
                signal.get("symbol", "UNKNOWN"),
                signal.get("type", signal.get("signal_type", "UNKNOWN")),
                signal.get("direction"),
                signal.get("strength"),
                signal.get("price"),
                signal.get("zscore"),
                signal.get("hurst"),
                signal.get("annual_vol"),
                signal.get("atr_pct"),
                signal.get("win_prob"),
                signal.get("edge"),
                signal.get("ev", signal.get("expected_value")),
                signal.get("kelly", signal.get("kelly_fraction")),
                signal.get("position_size"),
                signal.get("ev_verdict"),
                1 if was_traded else 0,
                trade_id,
            ))
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    #
    #  QUERIES — Trade History
    #

    def get_all_trades(self, status: str = None, limit: int = 100) -> List[Dict]:
        """Get all trades, optionally filtered by status."""
        conn = self._connect()
        try:
            if status:
                rows = conn.execute(
                    "SELECT * FROM trades WHERE status = ? ORDER BY open_time DESC LIMIT ?",
                    (status, limit)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM trades ORDER BY open_time DESC LIMIT ?",
                    (limit,)
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_trade(self, trade_id: str) -> Optional[Dict]:
        """Get a single trade by ID."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM trades WHERE trade_id = ?", (trade_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_trades_by_symbol(self, symbol: str) -> List[Dict]:
        """Get all trades for a specific symbol."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM trades WHERE symbol = ? ORDER BY open_time DESC",
                (symbol,)
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_trades_by_strategy(self, trade_type: str) -> List[Dict]:
        """Get all trades for a specific strategy type."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM trades WHERE trade_type = ? ORDER BY open_time DESC",
                (trade_type,)
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    #
    #  QUERIES — Analytics
    #

    def get_portfolio_summary(self) -> Dict:
        """Get high-level portfolio stats from all closed trades."""
        conn = self._connect()
        try:
            row = conn.execute("""
                SELECT
                    COUNT(*)                                    AS total_trades,
                    SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END)  AS wins,
                    SUM(CASE WHEN net_pnl <= 0 THEN 1 ELSE 0 END) AS losses,
                    ROUND(SUM(net_pnl), 4)                     AS total_pnl,
                    ROUND(AVG(net_pnl), 4)                     AS avg_pnl,
                    ROUND(AVG(CASE WHEN net_pnl > 0 THEN net_pnl END), 4) AS avg_win,
                    ROUND(AVG(CASE WHEN net_pnl <= 0 THEN ABS(net_pnl) END), 4) AS avg_loss,
                    ROUND(MAX(net_pnl), 4)                     AS best_trade,
                    ROUND(MIN(net_pnl), 4)                     AS worst_trade,
                    ROUND(SUM(size_dollars), 2)                AS total_volume,
                    MIN(open_time)                              AS first_trade,
                    MAX(COALESCE(close_time, open_time))       AS last_trade
                FROM trades
                WHERE status = 'CLOSED'
            """).fetchone()

            result = dict(row)
            total = result["total_trades"] or 0
            wins = result["wins"] or 0
            result["win_rate"] = round(wins / total * 100, 1) if total > 0 else 0
            avg_win = result["avg_win"] or 0
            avg_loss = result["avg_loss"] or 0
            losses = result["losses"] or 0
            result["profit_factor"] = round(
                (avg_win * wins) / (avg_loss * losses), 2
            ) if losses > 0 and avg_loss > 0 else 999.0
            return result
        finally:
            conn.close()

    def get_strategy_breakdown(self) -> List[Dict]:
        """Get P&L breakdown by strategy type."""
        conn = self._connect()
        try:
            rows = conn.execute("""
                SELECT
                    trade_type                                    AS strategy,
                    COUNT(*)                                      AS trades,
                    SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END) AS wins,
                    ROUND(SUM(net_pnl), 4)                       AS total_pnl,
                    ROUND(AVG(net_pnl), 4)                       AS avg_pnl,
                    ROUND(AVG(pnl_pct), 2)                       AS avg_pnl_pct,
                    ROUND(
                        SUM(CASE WHEN net_pnl > 0 THEN 1.0 ELSE 0 END) * 100.0
                        / COUNT(*), 1
                    )                                             AS win_rate
                FROM trades
                WHERE status = 'CLOSED'
                GROUP BY trade_type
                ORDER BY total_pnl DESC
            """).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_symbol_breakdown(self) -> List[Dict]:
        """Get P&L breakdown by symbol."""
        conn = self._connect()
        try:
            rows = conn.execute("""
                SELECT
                    symbol,
                    COUNT(*)                                      AS trades,
                    SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END) AS wins,
                    ROUND(SUM(net_pnl), 4)                       AS total_pnl,
                    ROUND(AVG(pnl_pct), 2)                       AS avg_pnl_pct,
                    ROUND(SUM(size_dollars), 2)                  AS total_volume
                FROM trades
                WHERE status = 'CLOSED'
                GROUP BY symbol
                ORDER BY total_pnl DESC
            """).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_daily_pnl(self, days: int = 30) -> List[Dict]:
        """Get daily P&L for the last N days."""
        conn = self._connect()
        try:
            rows = conn.execute("""
                SELECT * FROM daily_snapshots
                ORDER BY snapshot_date DESC
                LIMIT ?
            """, (days,)).fetchall()
            return [dict(r) for r in reversed(rows)]
        finally:
            conn.close()

    def get_equity_curve(self) -> List[Dict]:
        """Get the equity curve from all closed trades, ordered chronologically."""
        conn = self._connect()
        try:
            rows = conn.execute("""
                SELECT
                    trade_id, symbol, trade_type, direction,
                    close_time, net_pnl, pnl_pct, capital_after,
                    close_reason
                FROM trades
                WHERE status = 'CLOSED' AND close_time IS NOT NULL
                ORDER BY close_time ASC
            """).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_recent_sessions(self, limit: int = 10) -> List[Dict]:
        """Get recent trading sessions."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY start_time DESC LIMIT ?",
                (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_win_streak(self) -> Dict:
        """Calculate current and max win/loss streaks."""
        conn = self._connect()
        try:
            rows = conn.execute("""
                SELECT net_pnl FROM trades
                WHERE status = 'CLOSED'
                ORDER BY close_time ASC
            """).fetchall()

            if not rows:
                return {"current_streak": 0, "max_win_streak": 0, "max_loss_streak": 0}

            max_win = max_loss = cur_win = cur_loss = 0
            for r in rows:
                if r["net_pnl"] > 0:
                    cur_win += 1
                    cur_loss = 0
                    max_win = max(max_win, cur_win)
                else:
                    cur_loss += 1
                    cur_win = 0
                    max_loss = max(max_loss, cur_loss)

            current = cur_win if cur_win > 0 else -cur_loss
            return {
                "current_streak": current,
                "max_win_streak": max_win,
                "max_loss_streak": max_loss,
            }
        finally:
            conn.close()

    #
    #  QUERIES — Signals
    #

    def get_signal_stats(self) -> Dict:
        """Get stats on signals generated vs traded."""
        conn = self._connect()
        try:
            row = conn.execute("""
                SELECT
                    COUNT(*)                                    AS total_signals,
                    SUM(CASE WHEN was_traded = 1 THEN 1 ELSE 0 END) AS traded,
                    SUM(CASE WHEN was_traded = 0 THEN 1 ELSE 0 END) AS skipped,
                    ROUND(AVG(edge), 4)                        AS avg_edge,
                    ROUND(AVG(win_prob), 4)                    AS avg_win_prob,
                    ROUND(AVG(expected_value), 4)              AS avg_ev
                FROM signals
            """).fetchone()
            return dict(row)
        finally:
            conn.close()

    #
    #  UTILITY
    #

    def get_table_counts(self) -> Dict:
        """Get row counts for all tables."""
        conn = self._connect()
        try:
            counts = {}
            for table in ["trades", "sessions", "daily_snapshots", "signals"]:
                row = conn.execute(f"SELECT COUNT(*) as c FROM {table}").fetchone()
                counts[table] = row["c"]
            return counts
        finally:
            conn.close()

    def export_trades_json(self) -> str:
        """Export all trades as JSON string."""
        trades = self.get_all_trades(limit=9999)
        return json.dumps(trades, indent=2, default=str)

    def print_summary(self):
        """Pretty-print a portfolio summary to the console."""
        summary = self.get_portfolio_summary()
        streaks = self.get_win_streak()
        counts = self.get_table_counts()

        W = "\033[0m"; G = "\033[92m"; R = "\033[91m"
        Y = "\033[93m"; C = "\033[96m"; M = "\033[95m"; BLD = "\033[1m"

        pnl = summary.get("total_pnl", 0) or 0
        pnl_c = G if pnl >= 0 else R
        wr = summary.get("win_rate", 0) or 0
        wr_c = G if wr >= 60 else Y if wr >= 50 else R
        pf = summary.get("profit_factor", 0) or 0
        pf_c = G if pf >= 1.5 else Y if pf >= 1 else R

        print(f"\n{M}{''+''*62+''}{W}")
        print(f"{M}{W} {BLD} QUANT AGENT — DATABASE SUMMARY{W} {M}{W}")
        print(f"{M}{''+''*62+''}{W}")

        print(f"\n {Y}{W} Database: {C}{self.db_path}{W}")
        print(f" {Y}{W} Trades recorded: {C}{counts.get('trades', 0)}{W}")
        print(f" {Y}{W} Sessions: {C}{counts.get('sessions', 0)}{W}")
        print(f" {Y}{W} Daily snapshots: {C}{counts.get('daily_snapshots', 0)}{W}")
        print(f" {Y}{W} Signals logged: {C}{counts.get('signals', 0)}{W}")

        print(f"\n {BLD}{C} Performance {W}")
        print(f" {Y}{W} Total Trades: {C}{summary.get('total_trades', 0)}{W}")
        print(f" {Y}{W} Win / Loss: {G}{summary.get('wins', 0)}{W} / {R}{summary.get('losses', 0)}{W}")
        print(f" {Y}{W} Win Rate: {wr_c}{wr:.1f}%{W}")
        print(f" {Y}{W} Total P&L: {pnl_c}${pnl:+.4f}{W}")
        print(f" {Y}{W} Avg Win: {G}${summary.get('avg_win', 0) or 0:.4f}{W}")
        print(f" {Y}{W} Avg Loss: {R}${summary.get('avg_loss', 0) or 0:.4f}{W}")
        print(f" {Y}{W} Profit Factor: {pf_c}{pf:.2f}x{W}")
        print(f" {Y}{W} Best Trade: {G}${summary.get('best_trade', 0) or 0:+.4f}{W}")
        print(f" {Y}{W} Worst Trade: {R}${summary.get('worst_trade', 0) or 0:+.4f}{W}")

        print(f"\n {BLD}{C} Streaks {W}")
        cs = streaks.get("current_streak", 0)
        cs_c = G if cs > 0 else R if cs < 0 else Y
        print(f" {Y}{W} Current Streak: {cs_c}{'+' if cs > 0 else ''}{cs}{W}")
        print(f" {Y}{W} Max Win Streak: {G}{streaks.get('max_win_streak', 0)}{W}")
        print(f" {Y}{W} Max Loss Streak: {R}{streaks.get('max_loss_streak', 0)}{W}")

        print(f"\n {Y}{W} Volume Traded: {C}${summary.get('total_volume', 0) or 0:,.2f}{W}")
        print(f" {Y}{W} First Trade: {C}{summary.get('first_trade', 'N/A')}{W}")
        print(f" {Y}{W} Last Trade: {C}{summary.get('last_trade', 'N/A')}{W}")
        print(f"\n{M}{''*64}{W}\n")
