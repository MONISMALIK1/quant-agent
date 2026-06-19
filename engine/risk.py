"""
RISK ENGINE
============
The system that keeps you alive.
Handles: position sizing, circuit breakers, stop losses,
daily limits, portfolio-level risk, and drawdown protection.

Rule #1: Survive. Rule #2: Profit.
"""

import json
import os
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple
from core.math_engine import (
    kelly_binary_market, kelly_criterion,
    value_at_risk, garch_volatility_estimate,
    performance_metrics
)
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


class RiskEngine:
    """
    The guardian of your capital.
    Every trade passes through this before execution.
    """

    STATE_FILE = "risk_state.json"

    def __init__(self, capital: float = None):
        self.initial_capital = capital or config.TOTAL_CAPITAL
        self.current_capital = self.initial_capital
        self.peak_capital    = self.initial_capital
        self.daily_start     = self.initial_capital

        # In-memory records
        self.open_positions   = {}    # {trade_id: position_data}
        self.daily_trades     = []    # Today's trades
        self.all_returns      = []    # Historical daily returns
        self.daily_pnl        = 0.0

        # Circuit breaker state
        self.is_halted        = False
        self.halt_reason      = ""
        self.reduced_sizing   = False

        # Load state if exists
        self._load_state()

    #
    # GATE 1: Should we even trade today?
    #

    def can_trade(self) -> Tuple[bool, str]:
        """
        Master switch. Returns (can_trade, reason).
        ALL conditions must pass before any trade is placed.
        """
        # Circuit breaker — SELF-HEALING. A persisted drawdown halt must be
        # re-evaluated against CURRENT drawdown, not honored blindly forever.
        # Previously a halt set at a past trough (e.g. DD 13%) stuck permanently
        # even after capital fully recovered (the recurring "stuck breaker" bug),
        # because this short-circuited before re-checking. A proper breaker trips
        # on breach and RE-ARMS once conditions normalize.
        if self.is_halted:
            is_dd_halt = "drawdown" in self.halt_reason.lower()
            dd_now = self._current_drawdown()
            if is_dd_halt and dd_now < config.MAX_DRAWDOWN * 0.5:
                # Drawdown has recovered below half the limit — re-arm.
                self.is_halted   = False
                self.halt_reason = ""
                self._save_state()
            else:
                return False, f"HALT HALTED: {self.halt_reason}"

        # Check daily loss limit
        daily_loss_pct = self.daily_pnl / self.daily_start if self.daily_start > 0 else 0
        if daily_loss_pct <= -config.MAX_DAILY_LOSS:
            self._trigger_halt(f"Daily loss limit hit: {daily_loss_pct:.2%}")
            return False, f"HALT Daily loss limit: {daily_loss_pct:.2%} (limit: {config.MAX_DAILY_LOSS:.2%})"

        # Check total drawdown
        drawdown = self._current_drawdown()
        if drawdown >= config.MAX_DRAWDOWN:
            self._trigger_halt(f"Max drawdown hit: {drawdown:.2%}")
            return False, f"HALT Max drawdown: {drawdown:.2%} (limit: {config.MAX_DRAWDOWN:.2%})"

        # Soft checks — reduce sizing but allow trading
        if daily_loss_pct <= -config.MAX_DAILY_LOSS * 0.5:
            self.reduced_sizing = True
            return True, f"CAUTION Caution: {daily_loss_pct:.2%} daily loss. Sizing reduced 50%."

        if drawdown >= config.MAX_DRAWDOWN * 0.5:
            self.reduced_sizing = True
            return True, f"CAUTION Caution: {drawdown:.2%} drawdown. Sizing reduced 50%."

        self.reduced_sizing = False
        return True, "OK All systems normal"

    #
    # GATE 2: Validate a specific trade
    #

    def validate_trade(self, signal: Dict) -> Tuple[bool, str, Dict]:
        """
        Run a specific trade signal through all risk checks.

        Args:
            signal: Trade signal with edge, probability, size, etc.

        Returns:
            (approved, reason, adjusted_signal)
        """
        # 1. Global trading check
        can, reason = self.can_trade()
        if not can:
            return False, reason, signal

        # 2. Minimum edge requirement
        edge = signal.get("edge", signal.get("ev_per_dollar", 0))
        if edge < config.MIN_EDGE_REQUIRED:
            return False, f"Edge too thin: {edge:.3f} < {config.MIN_EDGE_REQUIRED:.3f}", signal

        # 3. Minimum win probability
        win_prob = signal.get("win_probability", signal.get("model_price", 0.5))
        if win_prob < config.MIN_WIN_PROBABILITY:
            return False, f"Win prob too low: {win_prob:.2%} < {config.MIN_WIN_PROBABILITY:.2%}", signal

        # 4. Liquidity check
        volume = signal.get("volume_24hr", 0)
        position = signal.get("position_size", 0)
        if volume > 0 and position > volume * 0.10:
            return False, f"Position too large vs liquidity: {position} > 10% of ${volume} volume", signal

        # 5. Correlation check — don't over-concentrate
        corr_check, corr_msg = self._check_correlation(signal)
        if not corr_check:
            return False, corr_msg, signal

        # 6. Max per-trade loss check
        stop_distance = signal.get("stop_distance", 0.05)
        max_loss_dollar = self.current_capital * config.MAX_LOSS_PER_TRADE
        max_allowed_size = max_loss_dollar / stop_distance if stop_distance > 0 else max_loss_dollar

        # Adjust signal size if needed
        adjusted = signal.copy()
        original_size = signal.get("position_size", 0)

        final_size = min(
            original_size,
            max_allowed_size,
            self.current_capital * config.MAX_POSITION_PCT
        )

        if self.reduced_sizing:
            final_size *= 0.5

        adjusted["position_size"] = round(final_size, 2)
        adjusted["size_reduced"]  = final_size < original_size
        adjusted["max_loss_dollar"] = round(final_size * stop_distance, 2)

        if final_size < 1.0:
            return False, f"Position too small after risk adjustment: ${final_size:.2f}", adjusted

        return True, "[OK] Trade approved", adjusted

    #
    # GATE 3: Position Sizing
    #

    def calculate_position_size(
        self,
        market_type: str,
        edge: float,
        win_probability: float,
        volatility: float = 0.20,
        market_price: float = 0.5,
    ) -> Dict:
        """
        Calculate the optimal position size for any trade type.

        Combines: Kelly + GARCH vol adjustment + Hard limits

        Args:
            market_type: "binary" (Polymarket) or "continuous" (stocks/crypto)
            edge: Net edge after costs
            win_probability: Your estimated win probability
            volatility: Annual volatility of the asset
            market_price: Current market price (for binary markets)
        """
        capital_available = self.current_capital

        if market_type == "binary":
            # Kelly for binary prediction market
            kelly = kelly_binary_market(
                your_probability=win_probability,
                market_price=market_price,
                fraction=config.KELLY_FRACTION
            )
            raw_fraction = kelly["safe_kelly"]

        else:
            # Kelly for continuous asset
            # Convert edge to payout ratio
            payout = edge / (1 - win_probability) if win_probability < 1 else edge
            kelly = kelly_criterion(
                win_probability=win_probability,
                win_payout=max(payout, 0.01),
                fraction=config.KELLY_FRACTION
            )
            raw_fraction = kelly["safe_kelly"]

        # Volatility adjustment
        # Target 15% annual portfolio vol
        target_vol = 0.15
        vol_mult   = min(1.0, target_vol / volatility) if volatility > 0 else 1.0

        # Apply reduced sizing if in caution mode
        caution_mult = 0.5 if self.reduced_sizing else 1.0

        # Final fraction
        final_fraction = raw_fraction * vol_mult * caution_mult

        # Hard caps
        final_fraction = min(
            final_fraction,
            config.MAX_POSITION_PCT      # Never more than 10% in one trade
        )

        dollar_size = capital_available * final_fraction

        # Minimum viable trade size
        if dollar_size < 5.0:
            return {
                "fraction": 0,
                "dollar_size": 0,
                "verdict": "TOO_SMALL — Trade not worth it at current capital"
            }

        return {
            "fraction":       round(final_fraction, 4),
            "dollar_size":    round(dollar_size, 2),
            "kelly_raw":      round(raw_fraction, 4),
            "vol_multiplier": round(vol_mult, 3),
            "caution_mult":   caution_mult,
            "verdict":        "SIZED",
            "explanation": (
                f"Kelly: {raw_fraction:.2%} → "
                f"Vol adj: ×{vol_mult:.2f} → "
                f"Caution: ×{caution_mult:.1f} → "
                f"Final: {final_fraction:.2%} = ${dollar_size:.2f}"
            )
        }

    #
    # POSITION MANAGEMENT
    #

    def open_position(self, trade: Dict) -> str:
        """Record a new open position."""
        trade_id = f"{trade.get('symbol', 'UNK')}_{datetime.now().strftime('%Y%m%d%H%M%S')}"

        self.open_positions[trade_id] = {
            **trade,
            "trade_id":   trade_id,
            "open_time":  datetime.now().isoformat(),
            "status":     "OPEN",
            "open_price": trade.get("trade_price", trade.get("price", 0)),
        }

        self.daily_trades.append(trade_id)
        self._save_state()
        return trade_id

    def close_position(self, trade_id: str, close_price: float, reason: str = "SIGNAL") -> Dict:
        """Close a position and update P&L."""
        if trade_id not in self.open_positions:
            return {"error": f"Trade {trade_id} not found"}

        pos       = self.open_positions[trade_id]
        open_price = pos.get("open_price", 0)
        size      = pos.get("position_size", 0)
        direction = pos.get("direction", "LONG")

        # Calculate P&L
        if direction == "LONG" or direction == "BUY_YES":
            pnl = (close_price - open_price) / open_price * size
        else:  # SHORT
            pnl = (open_price - close_price) / open_price * size

        pnl_pct = pnl / size if size > 0 else 0

        # Update capital
        self.current_capital += pnl
        self.daily_pnl       += pnl
        self.peak_capital     = max(self.peak_capital, self.current_capital)

        # Record return
        self.all_returns.append(pnl_pct)

        # Mark closed
        pos["status"]      = "CLOSED"
        pos["close_time"]  = datetime.now().isoformat()
        pos["close_price"] = close_price
        pos["pnl"]         = round(pnl, 4)
        pos["pnl_pct"]     = round(pnl_pct, 4)
        pos["close_reason"] = reason

        del self.open_positions[trade_id]
        self._save_state()

        return {
            "trade_id":    trade_id,
            "pnl":         round(pnl, 4),
            "pnl_pct":     round(pnl_pct * 100, 2),
            "reason":      reason,
            "capital_now": round(self.current_capital, 2),
        }

    def check_stop_losses(self, current_prices: Dict[str, float]) -> List[Dict]:
        """
        Check all open positions against their stop losses.
        Call this frequently (every 1-5 minutes in live trading).
        """
        triggers = []

        for trade_id, pos in list(self.open_positions.items()):
            symbol      = pos.get("symbol", "")
            current     = current_prices.get(symbol, 0)
            if not current:
                continue

            open_price  = pos.get("open_price", 0)
            stop_pct    = pos.get("stop_pct", 0.05)  # Default 5% stop
            direction   = pos.get("direction", "LONG")

            if direction in ("LONG", "BUY_YES"):
                stop_price = open_price * (1 - stop_pct)
                if current <= stop_price:
                    triggers.append({
                        "trade_id":    trade_id,
                        "action":      "CLOSE_STOP_LOSS",
                        "symbol":      symbol,
                        "open_price":  open_price,
                        "stop_price":  stop_price,
                        "current":     current,
                        "loss_pct":    round((current - open_price) / open_price * 100, 2),
                    })
            else:  # SHORT
                stop_price = open_price * (1 + stop_pct)
                if current >= stop_price:
                    triggers.append({
                        "trade_id":    trade_id,
                        "action":      "CLOSE_STOP_LOSS",
                        "symbol":      symbol,
                        "open_price":  open_price,
                        "stop_price":  stop_price,
                        "current":     current,
                        "loss_pct":    round((open_price - current) / open_price * 100, 2),
                    })

        return triggers

    #
    # PORTFOLIO STATUS
    #

    def portfolio_status(self) -> Dict:
        """
        Complete portfolio snapshot.
        What you see on the dashboard.
        """
        drawdown  = self._current_drawdown()
        daily_pct = self.daily_pnl / self.daily_start if self.daily_start > 0 else 0

        # Performance metrics
        perf = {}
        if len(self.all_returns) >= 5:
            perf = performance_metrics(self.all_returns)

        # VaR
        var_result = {}
        if len(self.all_returns) >= 30:
            var_result = value_at_risk(
                self.current_capital,
                self.all_returns
            )

        can, status_msg = self.can_trade()

        return {
            "capital": {
                "current":      round(self.current_capital, 2),
                "initial":      round(self.initial_capital, 2),
                "peak":         round(self.peak_capital, 2),
                "total_return": round((self.current_capital / self.initial_capital - 1) * 100, 2),
            },
            "today": {
                "pnl":          round(self.daily_pnl, 2),
                "pnl_pct":      round(daily_pct * 100, 2),
                "trades":       len(self.daily_trades),
                "open_positions": len(self.open_positions),
            },
            "risk": {
                "drawdown":     round(drawdown * 100, 2),
                "max_allowed":  round(config.MAX_DRAWDOWN * 100, 2),
                "daily_limit":  round(config.MAX_DAILY_LOSS * 100, 2),
                "var_95":       var_result.get("var_dollar", "N/A"),
                "is_halted":    self.is_halted,
                "reduced":      self.reduced_sizing,
                "status":       status_msg,
            },
            "performance": {
                "sharpe":       perf.get("sharpe_ratio", "N/A"),
                "win_rate":     f"{perf.get('win_rate', 0) * 100:.1f}%",
                "total_trades": perf.get("total_trades", 0),
                "grade":        perf.get("grade", "N/A"),
            }
        }

    def new_day(self):
        """Call at start of each trading day to reset daily counters."""
        if self.daily_pnl != 0:
            daily_return = self.daily_pnl / self.daily_start
            self.all_returns.append(daily_return)

        self.daily_start  = self.current_capital
        self.daily_pnl    = 0.0
        self.daily_trades = []

        # Reset halt if it was for daily limit (not drawdown)
        if self.is_halted and "daily" in self.halt_reason.lower():
            self.is_halted   = False
            self.halt_reason = ""

        # Also reset a max-drawdown halt if the drawdown has recovered
        # (capital has grown back above the threshold since the halt was set)
        if self.is_halted and "drawdown" in self.halt_reason.lower():
            current_dd = self._current_drawdown()
            if current_dd < config.MAX_DRAWDOWN * 0.5:   # recovered to below 50% of limit
                self.is_halted   = False
                self.halt_reason = ""
                print(f"  [OK] Drawdown recovered to {current_dd:.2%}. Halt cleared.")

        self._save_state()
        print(f" New day started. Capital: ${self.current_capital:.2f}")

    #
    # INTERNAL HELPERS
    #

    def _current_drawdown(self) -> float:
        if self.peak_capital <= 0:
            return 0
        return max(0, (self.peak_capital - self.current_capital) / self.peak_capital)

    def _trigger_halt(self, reason: str):
        self.is_halted   = True
        self.halt_reason = reason
        print(f"\n [ALERT] CIRCUIT BREAKER TRIGGERED: {reason}")
        self._save_state()

    def _check_correlation(self, signal: Dict) -> Tuple[bool, str]:
        """
        Basic correlation check — don't hold too many similar positions.
        """
        signal_type = signal.get("type", "")
        same_type   = sum(
            1 for pos in self.open_positions.values()
            if pos.get("type", "") == signal_type
        )

        max_same_type = 3  # Max 3 positions of same type
        if same_type >= max_same_type:
            return False, f"Too many {signal_type} positions ({same_type}/{max_same_type})"

        return True, "OK"

    def _save_state(self):
        """Persist risk state to disk."""
        state = {
            "current_capital": self.current_capital,
            "peak_capital":    self.peak_capital,
            "daily_start":     self.daily_start,
            "daily_pnl":       self.daily_pnl,
            "all_returns":     self.all_returns[-252:],  # Keep 1 year
            "is_halted":       self.is_halted,
            "halt_reason":     self.halt_reason,
            "last_updated":    datetime.now().isoformat(),
        }
        try:
            with open(self.STATE_FILE, "w") as f:
                json.dump(state, f, indent=2)
        except Exception:
            pass

    def _load_state(self):
        """Load persisted risk state."""
        try:
            if os.path.exists(self.STATE_FILE):
                with open(self.STATE_FILE) as f:
                    state = json.load(f)
                self.current_capital = state.get("current_capital", self.initial_capital)
                self.peak_capital    = state.get("peak_capital", self.initial_capital)
                self.daily_start     = state.get("daily_start", self.initial_capital)
                self.daily_pnl       = state.get("daily_pnl", 0)
                self.all_returns     = state.get("all_returns", [])
                self.is_halted       = state.get("is_halted", False)
                self.halt_reason     = state.get("halt_reason", "")

                # Auto-clear a stale drawdown halt if the actual drawdown
                # has recovered below 50% of the limit.  This handles the
                # case where capital grew back after the halt was saved.
                if self.is_halted and "drawdown" in self.halt_reason.lower():
                    actual_dd = self._current_drawdown()
                    if actual_dd < config.MAX_DRAWDOWN * 0.5:
                        self.is_halted   = False
                        self.halt_reason = ""
                        # PERSIST the heal. Previously this cleared the halt only
                        # in memory, so risk_state.json stayed halted=True forever
                        # and the supervisor (which reads the file) reported a
                        # permanently "STUCK" breaker. Write the corrected state.
                        self._save_state()
        except Exception:
            pass
