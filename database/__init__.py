"""
QUANT AGENT — DATABASE MODULE
===============================
SQLite database for persistent paper trading records.
Tracks trades, sessions, daily snapshots, and signals.
"""

from database.models import TradingDatabase

__all__ = ["TradingDatabase"]
