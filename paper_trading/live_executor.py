"""
LIVE EXECUTION ENGINE
======================
Replaces the paper simulator when PAPER_TRADING = False.
Routes orders to real brokers (Binance for crypto, Alpaca for stocks).

DO NOT USE until all graduation criteria are met:
  - 90 days profitable paper trading
  - 60%+ win rate
  - ML accuracy 70%+
  - Max drawdown < 8% across full paper period

Usage:
    from paper_trading.live_executor import LiveExecutor
    executor = LiveExecutor()
    result = executor.execute_trade(signal)
"""

import os
import sys
import time
from datetime import datetime
from typing import Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


class LiveExecutor:
    """
    Executes real orders on Binance (crypto) or Alpaca (stocks).
    Has its own safety layer on top of the risk engine.
    """

    MAX_SINGLE_ORDER_USD = 100.0    # Hard cap per order until proven stable
    MAX_DAILY_ORDERS     = 10       # Max real orders per day
    STARTUP_LOCK_DAYS    = 7        # Run with tiny sizes for first 7 days live

    def __init__(self):
        if config.PAPER_TRADING:
            raise RuntimeError(
                "LiveExecutor loaded but PAPER_TRADING is True. "
                "Set PAPER_TRADING = False in config.py only after 90 days."
            )

        self.binance  = self._init_binance()
        self.alpaca   = self._init_alpaca()
        self.order_count_today = 0
        self.live_start_date   = datetime.now()

        print("\n  [LIVE] REAL MONEY MODE ACTIVE")
        print(f"  [LIVE] Max order size: ${self.MAX_SINGLE_ORDER_USD}")
        print(f"  [LIVE] Max daily orders: {self.MAX_DAILY_ORDERS}")
        print(f"  [LIVE] Startup lock period: {self.STARTUP_LOCK_DAYS} days")
        print()

    # -------------------------------------------------------------------
    # MAIN ENTRY POINT
    # -------------------------------------------------------------------

    def execute_trade(self, signal: Dict) -> Dict:
        """
        Execute a real order. Mirrors PaperTradingSimulator.execute_trade() interface.
        """
        # Daily order cap
        if self.order_count_today >= self.MAX_DAILY_ORDERS:
            return {"executed": False, "error": f"Daily order cap hit ({self.MAX_DAILY_ORDERS})"}

        symbol     = signal.get("symbol", "")
        size       = signal.get("position_size", 0)
        direction  = signal.get("direction", "LONG")
        trade_type = signal.get("type", "")

        # Hard size cap (extra safety on top of risk engine)
        days_live = (datetime.now() - self.live_start_date).days
        cap = self.MAX_SINGLE_ORDER_USD
        if days_live < self.STARTUP_LOCK_DAYS:
            cap = min(cap, 25.0)   # First week: max $25 per trade
        size = min(size, cap)

        if size < 1.0:
            return {"executed": False, "error": f"Size too small after cap: ${size:.2f}"}

        # Route to correct broker
        if symbol.endswith("USDT") or "USDT" in symbol:
            return self._execute_binance(signal, size, direction)
        elif trade_type in ("MOMENTUM", "MEAN_REVERSION") and not symbol.endswith("USDT"):
            return self._execute_alpaca(signal, size, direction)
        else:
            return {"executed": False, "error": f"Unknown routing for symbol: {symbol}"}

    def close_trade(self, trade_id: str, close_price: float, reason: str = "SIGNAL") -> Dict:
        """Close a live position."""
        # In live trading, positions are tracked by broker
        # This would query open orders and send a market close
        print(f"  [LIVE] Closing {trade_id} at ${close_price:.4f} — {reason}")
        # Implementation: call self.binance.order() or self.alpaca.close_position()
        return {"trade_id": trade_id, "reason": reason, "note": "implement broker close here"}

    # -------------------------------------------------------------------
    # BINANCE EXECUTION
    # -------------------------------------------------------------------

    def _execute_binance(self, signal: Dict, size: float, direction: str) -> Dict:
        """Place a real spot order on Binance."""
        if not self.binance:
            return {"executed": False, "error": "Binance client not initialized — check API keys"}

        symbol    = signal["symbol"]
        price     = signal.get("trade_price", signal.get("price", 0))

        if price <= 0:
            return {"executed": False, "error": "Invalid price"}

        qty = round(size / price, 6)

        try:
            side = "BUY" if direction in ("LONG", "BUY") else "SELL"

            order = self.binance.create_order(
                symbol   = symbol,
                side     = side,
                type     = "MARKET",       # Market order for immediate fill
                quoteOrderQty = size,      # Spend exactly $size USD
            )

            self.order_count_today += 1

            fill_price = float(order.get("fills", [{}])[0].get("price", price))
            fill_qty   = float(order.get("executedQty", qty))
            commission = float(order.get("fills", [{}])[0].get("commission", size * 0.001))

            print(f"\n  [LIVE] BINANCE ORDER PLACED:")
            print(f"     Symbol:    {symbol}")
            print(f"     Side:      {side}")
            print(f"     Size:      ${size:.2f}")
            print(f"     Fill:      ${fill_price:.4f} x {fill_qty:.6f}")
            print(f"     OrderID:   {order.get('orderId')}")

            return {
                "executed":   True,
                "trade_id":   str(order.get("orderId")),
                "symbol":     symbol,
                "fill_price": fill_price,
                "shares":     fill_qty,
                "commission": commission,
                "broker":     "binance",
                "raw_order":  order,
            }

        except Exception as e:
            return {"executed": False, "error": f"Binance order failed: {str(e)}"}

    # -------------------------------------------------------------------
    # ALPACA EXECUTION
    # -------------------------------------------------------------------

    def _execute_alpaca(self, signal: Dict, size: float, direction: str) -> Dict:
        """Place a real order on Alpaca (stocks)."""
        if not self.alpaca:
            return {"executed": False, "error": "Alpaca client not initialized — check API keys"}

        symbol = signal["symbol"]
        side   = "buy" if direction in ("LONG", "BUY") else "sell"

        try:
            order = self.alpaca.submit_order(
                symbol        = symbol,
                notional      = size,       # Dollar amount (fractional shares)
                side          = side,
                type          = "market",
                time_in_force = "day",
            )

            self.order_count_today += 1

            print(f"\n  [LIVE] ALPACA ORDER PLACED:")
            print(f"     Symbol:   {symbol}")
            print(f"     Side:     {side}")
            print(f"     Notional: ${size:.2f}")
            print(f"     OrderID:  {order.id}")

            return {
                "executed": True,
                "trade_id": order.id,
                "symbol":   symbol,
                "broker":   "alpaca",
            }

        except Exception as e:
            return {"executed": False, "error": f"Alpaca order failed: {str(e)}"}

    # -------------------------------------------------------------------
    # CLIENT INIT
    # -------------------------------------------------------------------

    def _init_binance(self):
        """Initialize Binance client if keys are configured."""
        if not config.BINANCE_API_KEY or not config.BINANCE_SECRET:
            print("  [WARN] Binance API keys not set — crypto execution unavailable")
            return None
        try:
            from binance.client import Client
            client = Client(config.BINANCE_API_KEY, config.BINANCE_SECRET)
            # Test connectivity
            client.ping()
            print("  [OK] Binance connected")
            return client
        except ImportError:
            print("  [WARN] python-binance not installed. Run: pip3 install python-binance")
            return None
        except Exception as e:
            print(f"  [FAIL] Binance init failed: {e}")
            return None

    def _init_alpaca(self):
        """Initialize Alpaca client if keys are configured."""
        if not config.ALPACA_API_KEY or not config.ALPACA_SECRET:
            return None
        try:
            import alpaca_trade_api as tradeapi
            client = tradeapi.REST(
                config.ALPACA_API_KEY,
                config.ALPACA_SECRET,
                config.ALPACA_BASE_URL,
            )
            account = client.get_account()
            print(f"  [OK] Alpaca connected — buying power: ${float(account.buying_power):.2f}")
            return client
        except ImportError:
            print("  [WARN] alpaca-trade-api not installed. Run: pip3 install alpaca-trade-api")
            return None
        except Exception as e:
            print(f"  [FAIL] Alpaca init failed: {e}")
            return None
