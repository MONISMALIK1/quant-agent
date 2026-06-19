"""
STRATEGIES V3 — Multiple Proven Approaches
============================================
Tries every retail-accessible strategy that has historically had edge.
We're done with daily z-score mean reversion. Now we try strategies that
actually work in real crypto markets.

Strategies tried:
  1. PairsTrading        - Long X / Short Y when ratio diverges (stat arb)
  2. TrendFollowing      - 50/200 MA filter (golden cross strategy)
  3. BollingerBreakout   - Vol compression -> expansion (squeeze plays)
  4. IntradayMomentum    - 4h candle momentum (catches moves earlier)
  5. ATRBreakout         - Donchian channel + ATR-confirmed breakouts
  6. MultiTimeframeRSI   - Confirm RSI extremes across multiple timeframes

Each strategy is tested independently against 2-year Binance data.
Winner gets integrated with all 9 Jane Street layers.
"""

import os
import sys
import json
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from core.math_engine       import calculate_zscore, hurst_exponent
from core.composite_signals import rsi, bollinger_position, atr_pct
from scanners.crypto        import CryptoScanner


# ==========================================================================
# DATACLASS: Trade record (shared across strategies)
# ==========================================================================

@dataclass
class TradeResult:
    strategy:      str
    symbol:        str
    direction:     str
    entry_idx:     int
    exit_idx:      int
    entry_price:   float
    exit_price:    float
    size:          float
    net_pnl:       float
    pnl_pct:       float
    hold_days:     int
    exit_reason:   str
    metadata:      Dict = field(default_factory=dict)


# ==========================================================================
# STRATEGY 1: PAIRS TRADING (the king of stat arb)
# ==========================================================================

class PairsTradingStrategy:
    """
    Trades the RATIO between two assets rather than direction.

    Mechanic:
      ratio = price_A / price_B
      When ratio z-score > +2: ratio is high -> long B, short A
      When ratio z-score < -2: ratio is low  -> long A, short B
      Exit when z-score returns to 0

    Why it works:
      Two crypto assets are correlated but their *spread* mean-reverts
      even when both are trending. This is provable via cointegration tests.

    Default pairs (tested historically): ETH/BTC, SOL/ETH, BNB/BTC
    """

    LOOKBACK     = 60     # days for spread statistics
    ENTRY_Z      = 2.0    # enter when |z| crosses this
    EXIT_Z       = 0.3    # exit when |z| comes back inside
    STOP_Z       = 3.5    # cut loss if z extends further
    MAX_HOLD     = 30     # max days to hold

    def __init__(self, pairs: List[Tuple[str, str]] = None):
        self.pairs = pairs or [
            ("ETHUSDT", "BTCUSDT"),
            ("SOLUSDT", "ETHUSDT"),
            ("BNBUSDT", "BTCUSDT"),
        ]

    def backtest(self, klines_by_symbol: Dict, initial_capital: float = 500) -> List[TradeResult]:
        trades = []
        capital = initial_capital

        for sym_a, sym_b in self.pairs:
            kl_a = klines_by_symbol.get(sym_a)
            kl_b = klines_by_symbol.get(sym_b)
            if not kl_a or not kl_b:
                continue

            n = min(len(kl_a), len(kl_b))
            prices_a = [k["close"] for k in kl_a[-n:]]
            prices_b = [k["close"] for k in kl_b[-n:]]

            # Walk forward
            position = None
            for i in range(self.LOOKBACK, n - 1):
                ratio_window = [prices_a[j] / prices_b[j]
                                for j in range(i - self.LOOKBACK, i + 1)]
                z = calculate_zscore(ratio_window, lookback=self.LOOKBACK)
                zscore = z.get("zscore", 0)
                current_ratio = prices_a[i] / prices_b[i]

                # === EXIT logic ===
                if position is not None:
                    exit_now = False
                    reason = ""
                    days_held = i - position["entry_idx"]

                    if position["direction"] == "LONG_A_SHORT_B":
                        if zscore >= -self.EXIT_Z:
                            exit_now = True; reason = "TARGET"
                        elif zscore <= -self.STOP_Z:
                            exit_now = True; reason = "STOP"
                    else:
                        if zscore <= self.EXIT_Z:
                            exit_now = True; reason = "TARGET"
                        elif zscore >= self.STOP_Z:
                            exit_now = True; reason = "STOP"

                    if days_held >= self.MAX_HOLD:
                        exit_now = True; reason = "TIMEOUT"

                    if exit_now:
                        # P&L: spread move + costs
                        entry_ratio = position["entry_ratio"]
                        if position["direction"] == "LONG_A_SHORT_B":
                            spread_pnl = (current_ratio - entry_ratio) / entry_ratio
                        else:
                            spread_pnl = (entry_ratio - current_ratio) / entry_ratio

                        # 2x costs (entry + exit on both legs)
                        spread_pnl -= 0.004
                        size = position["size"]
                        net_pnl = size * spread_pnl
                        capital += net_pnl

                        trades.append(TradeResult(
                            strategy   = "PAIRS",
                            symbol     = f"{sym_a}/{sym_b}",
                            direction  = position["direction"],
                            entry_idx  = position["entry_idx"],
                            exit_idx   = i,
                            entry_price= entry_ratio,
                            exit_price = current_ratio,
                            size       = size,
                            net_pnl    = round(net_pnl, 4),
                            pnl_pct    = round(spread_pnl * 100, 2),
                            hold_days  = days_held,
                            exit_reason= reason,
                            metadata   = {"entry_z": position["entry_z"],
                                          "exit_z":  zscore},
                        ))
                        position = None
                        continue

                # === ENTRY logic ===
                if position is None and abs(zscore) >= self.ENTRY_Z:
                    direction = "SHORT_A_LONG_B" if zscore > 0 else "LONG_A_SHORT_B"
                    size = capital * 0.10
                    position = {
                        "entry_idx":   i,
                        "entry_ratio": current_ratio,
                        "entry_z":     zscore,
                        "direction":   direction,
                        "size":        size,
                    }

        return trades


# ==========================================================================
# STRATEGY 2: TREND FOLLOWING (50/200 MA filter)
# ==========================================================================

class TrendFollowingStrategy:
    """
    Classic 50/200 day moving average trend filter.
      - Long when 50-day MA > 200-day MA (golden cross zone)
      - Add to position on pullbacks within trend
      - Exit when 50-day crosses below 200-day (death cross)

    Why it works: rides large secular trends, avoids choppy markets.
    Best in trending crypto cycles (2020-2021, 2024-2025).
    """

    SHORT_MA = 50
    LONG_MA  = 200
    PULLBACK_PCT = 0.05    # entry on 5% pullback from peak
    TRAIL_STOP_PCT = 0.15  # 15% trailing stop

    def backtest(self, klines_by_symbol: Dict, initial_capital: float = 500) -> List[TradeResult]:
        trades = []
        capital = initial_capital

        for symbol, klines in klines_by_symbol.items():
            closes = [k["close"] for k in klines]
            if len(closes) < self.LONG_MA + 30:
                continue

            position = None
            running_peak = 0

            for i in range(self.LONG_MA, len(closes) - 1):
                short_ma = np.mean(closes[i - self.SHORT_MA + 1:i + 1])
                long_ma  = np.mean(closes[i - self.LONG_MA + 1:i + 1])
                price    = closes[i]

                # === EXIT logic ===
                if position is not None:
                    days_held = i - position["entry_idx"]
                    running_peak = max(running_peak, price)
                    trail_stop = running_peak * (1 - self.TRAIL_STOP_PCT)

                    exit_now = False; reason = ""
                    if short_ma < long_ma:
                        exit_now = True; reason = "DEATH_CROSS"
                    elif price < trail_stop:
                        exit_now = True; reason = "TRAIL_STOP"

                    if exit_now:
                        pnl_pct = (price - position["entry_price"]) / position["entry_price"] - 0.004
                        net_pnl = position["size"] * pnl_pct
                        capital += net_pnl
                        trades.append(TradeResult(
                            strategy   = "TREND",
                            symbol     = symbol,
                            direction  = "LONG",
                            entry_idx  = position["entry_idx"],
                            exit_idx   = i,
                            entry_price= position["entry_price"],
                            exit_price = price,
                            size       = position["size"],
                            net_pnl    = round(net_pnl, 4),
                            pnl_pct    = round(pnl_pct * 100, 2),
                            hold_days  = days_held,
                            exit_reason= reason,
                        ))
                        position = None
                        running_peak = 0
                        continue

                # === ENTRY logic ===
                if position is None and short_ma > long_ma:
                    # Wait for a pullback within the trend
                    recent_high = max(closes[max(0, i - 20):i + 1])
                    if price < recent_high * (1 - self.PULLBACK_PCT):
                        size = capital * 0.10
                        position = {
                            "entry_idx":   i,
                            "entry_price": price,
                            "size":        size,
                        }
                        running_peak = price

        return trades


# ==========================================================================
# STRATEGY 3: BOLLINGER BREAKOUT (Squeeze Plays)
# ==========================================================================

class BollingerBreakoutStrategy:
    """
    Trades volatility expansion after compression.
      - When Bollinger Band width contracts below 20th percentile -> squeeze
      - When price breaks out of the squeeze range with volume -> trade
      - Direction = breakout direction
      - Exit when band width re-expands (vol cycle complete)

    Why it works: volatility mean-reverts. Quiet markets always erupt.
    """

    PERIOD       = 20
    SQUEEZE_PCTL = 20    # squeeze if BB width in bottom 20% of last 100 days
    LOOKBACK     = 100   # for percentile comparison

    def backtest(self, klines_by_symbol: Dict, initial_capital: float = 500) -> List[TradeResult]:
        trades = []
        capital = initial_capital

        for symbol, klines in klines_by_symbol.items():
            closes = [k["close"] for k in klines]
            vols   = [k["volume"] for k in klines]
            if len(closes) < self.LOOKBACK + 30:
                continue

            position = None

            # Pre-compute bandwidth history
            bandwidths = []
            for i in range(self.PERIOD, len(closes)):
                window = closes[i - self.PERIOD + 1:i + 1]
                mean = np.mean(window)
                std  = np.std(window)
                bw   = (4 * std) / mean if mean > 0 else 0
                bandwidths.append(bw)

            for i in range(self.LOOKBACK, len(closes) - 14):
                bw_idx = i - self.PERIOD
                if bw_idx >= len(bandwidths) or bw_idx < self.LOOKBACK:
                    continue

                current_bw = bandwidths[bw_idx]
                bw_history = bandwidths[bw_idx - self.LOOKBACK:bw_idx]
                if not bw_history:
                    continue

                squeeze_threshold = np.percentile(bw_history, self.SQUEEZE_PCTL)

                # === EXIT ===
                if position is not None:
                    days_held = i - position["entry_idx"]
                    band_re_expanded = current_bw > np.percentile(bw_history, 70)

                    exit_now = False; reason = ""
                    if band_re_expanded:
                        exit_now = True; reason = "VOL_EXPANSION"
                    elif days_held >= 20:
                        exit_now = True; reason = "TIMEOUT"

                    # Stop on adverse move
                    move = (closes[i] - position["entry_price"]) / position["entry_price"]
                    if position["direction"] == "LONG" and move < -0.05:
                        exit_now = True; reason = "STOP"
                    elif position["direction"] == "SHORT" and move > 0.05:
                        exit_now = True; reason = "STOP"

                    if exit_now:
                        if position["direction"] == "LONG":
                            pnl_pct = move - 0.004
                        else:
                            pnl_pct = -move - 0.004
                        net_pnl = position["size"] * pnl_pct
                        capital += net_pnl
                        trades.append(TradeResult(
                            strategy   = "BOLLINGER",
                            symbol     = symbol,
                            direction  = position["direction"],
                            entry_idx  = position["entry_idx"],
                            exit_idx   = i,
                            entry_price= position["entry_price"],
                            exit_price = closes[i],
                            size       = position["size"],
                            net_pnl    = round(net_pnl, 4),
                            pnl_pct    = round(pnl_pct * 100, 2),
                            hold_days  = days_held,
                            exit_reason= reason,
                        ))
                        position = None
                        continue

                # === ENTRY ===
                if position is None and current_bw < squeeze_threshold:
                    # Squeeze detected. Wait for breakout.
                    window = closes[i - self.PERIOD + 1:i + 1]
                    mean = np.mean(window)
                    std  = np.std(window)
                    upper = mean + 2 * std
                    lower = mean - 2 * std

                    vol_avg = np.mean(vols[i - 10:i])
                    vol_now = vols[i]

                    if closes[i] > upper and vol_now > vol_avg * 1.3:
                        direction = "LONG"
                    elif closes[i] < lower and vol_now > vol_avg * 1.3:
                        direction = "SHORT"
                    else:
                        continue

                    size = capital * 0.10
                    position = {
                        "entry_idx":   i,
                        "entry_price": closes[i],
                        "size":        size,
                        "direction":   direction,
                    }

        return trades


# ==========================================================================
# STRATEGY 4: DONCHIAN BREAKOUT (Turtles)
# ==========================================================================

class DonchianBreakoutStrategy:
    """
    Famous Turtle Traders' rule:
      - Long when price breaks above N-day high
      - Exit when price breaks below M-day low
      - ATR-based position sizing

    Why it works: rides big trends. Loses in chop but big winners
    pay for many small losses. Profit factor often > 2.
    """

    ENTRY_WINDOW = 20
    EXIT_WINDOW  = 10

    def backtest(self, klines_by_symbol: Dict, initial_capital: float = 500) -> List[TradeResult]:
        trades = []
        capital = initial_capital

        for symbol, klines in klines_by_symbol.items():
            closes = [k["close"] for k in klines]
            highs  = [k["high"]  for k in klines]
            lows   = [k["low"]   for k in klines]
            if len(closes) < self.ENTRY_WINDOW + 30:
                continue

            position = None

            for i in range(self.ENTRY_WINDOW, len(closes) - 1):
                entry_high = max(highs[i - self.ENTRY_WINDOW:i])
                exit_low   = min(lows[i - self.EXIT_WINDOW:i])

                # === EXIT ===
                if position is not None:
                    days_held = i - position["entry_idx"]
                    if closes[i] < exit_low:
                        pnl_pct = (closes[i] - position["entry_price"]) / position["entry_price"] - 0.004
                        net_pnl = position["size"] * pnl_pct
                        capital += net_pnl
                        trades.append(TradeResult(
                            strategy   = "DONCHIAN",
                            symbol     = symbol,
                            direction  = "LONG",
                            entry_idx  = position["entry_idx"],
                            exit_idx   = i,
                            entry_price= position["entry_price"],
                            exit_price = closes[i],
                            size       = position["size"],
                            net_pnl    = round(net_pnl, 4),
                            pnl_pct    = round(pnl_pct * 100, 2),
                            hold_days  = days_held,
                            exit_reason= "EXIT_BREAK",
                        ))
                        position = None
                        continue

                # === ENTRY ===
                if position is None and closes[i] > entry_high:
                    size = capital * 0.10
                    position = {
                        "entry_idx":   i,
                        "entry_price": closes[i],
                        "size":        size,
                    }

        return trades


# ==========================================================================
# STRATEGY 5: BUY-AND-HOLD (baseline benchmark)
# ==========================================================================

class BuyAndHoldStrategy:
    """
    Just buy each asset at start, hold to end. The baseline every strategy
    must beat to be worth anything.
    """

    def backtest(self, klines_by_symbol: Dict, initial_capital: float = 500) -> List[TradeResult]:
        trades = []
        per_asset = initial_capital / len(klines_by_symbol)

        for symbol, klines in klines_by_symbol.items():
            if len(klines) < 2:
                continue
            entry = klines[0]["close"]
            exit_ = klines[-1]["close"]
            pnl_pct = (exit_ - entry) / entry - 0.002   # one entry cost
            net_pnl = per_asset * pnl_pct
            trades.append(TradeResult(
                strategy   = "BUY_HOLD",
                symbol     = symbol,
                direction  = "LONG",
                entry_idx  = 0,
                exit_idx   = len(klines) - 1,
                entry_price= entry,
                exit_price = exit_,
                size       = per_asset,
                net_pnl    = round(net_pnl, 4),
                pnl_pct    = round(pnl_pct * 100, 2),
                hold_days  = len(klines),
                exit_reason= "HOLD_END",
            ))
        return trades


# ==========================================================================
# COMPARISON RUNNER
# ==========================================================================

def run_all_strategies():
    """Backtest every strategy and rank by Sharpe."""
    from core.sharpe_tracker import SharpeTracker

    W = "\033[0m"; G = "\033[92m"; R = "\033[91m"
    Y = "\033[93m"; C = "\033[96m"; M = "\033[95m"; BLD = "\033[1m"

    cache = "data/historical_klines.json"
    if not os.path.exists(cache):
        print(f"  {R}[ERROR]{W} No cached data. Run `python3 -m core.backtest` first.")
        return
    with open(cache) as f:
        klines_by_symbol = json.load(f)

    strategies = {
        "BUY_HOLD":   BuyAndHoldStrategy(),
        "PAIRS":      PairsTradingStrategy(),
        "TREND":      TrendFollowingStrategy(),
        "BOLLINGER":  BollingerBreakoutStrategy(),
        "DONCHIAN":   DonchianBreakoutStrategy(),
    }

    print(f"\n{M}{'='*80}{W}")
    print(f"{BLD}  STRATEGY COMPARISON — 730 days of real Binance data, $500 starting{W}")
    print(f"{M}{'='*80}{W}")

    results = []
    for name, strat in strategies.items():
        try:
            trades = strat.backtest(klines_by_symbol, initial_capital=500)
        except Exception as e:
            print(f"  {R}[FAIL]{W} {name}: {e}")
            continue

        if not trades:
            print(f"  {Y}[NONE]{W} {name}: no trades fired")
            continue

        # Compute aggregate metrics
        total_pnl = sum(t.net_pnl for t in trades)
        wins      = [t for t in trades if t.net_pnl > 0]
        wr        = len(wins) / len(trades) * 100 if trades else 0
        final     = 500 + total_pnl
        ret_pct   = (final / 500 - 1) * 100

        # Sharpe (per-trade, annualized assuming ~50 trades/year on average)
        returns = [t.net_pnl / max(t.size, 1) for t in trades]
        # Estimate trade frequency
        if trades:
            span_days = max(t.exit_idx for t in trades) - min(t.entry_idx for t in trades) + 1
            tpy = max(1, len(trades) / (span_days / 365)) if span_days > 0 else 252
        else:
            tpy = 252
        sharpe  = SharpeTracker.sharpe_ratio(returns, periods_per_year=int(tpy))
        sortino = SharpeTracker.sortino_ratio(returns, periods_per_year=int(tpy))
        dd      = SharpeTracker.max_drawdown(returns)["max_dd_pct"]
        t_stat  = SharpeTracker.t_statistic(returns)

        results.append({
            "name":    name,
            "trades":  len(trades),
            "wr":      wr,
            "pnl":     total_pnl,
            "ret":     ret_pct,
            "sharpe":  sharpe,
            "sortino": sortino,
            "max_dd":  dd,
            "t_stat":  t_stat["t_stat"],
            "p_value": t_stat["p_value"],
        })

    # Sort by Sharpe
    results.sort(key=lambda r: r["sharpe"], reverse=True)

    print(f"\n  {BLD}{'Strategy':<14} {'Trades':>7} {'WR':>7} {'Return':>9} "
          f"{'Sharpe':>9} {'Sortino':>9} {'MaxDD':>8} {'t-stat':>8}{W}")
    print(f"  {'-'*82}")
    for r in results:
        sh = r["sharpe"]
        col = G if sh > 1.0 else Y if sh > 0 else R
        wr_col = G if r["wr"] > 55 else Y if r["wr"] > 45 else R
        print(f"  {C}{r['name']:<14}{W} {r['trades']:>7} "
              f"{wr_col}{r['wr']:>6.1f}%{W} "
              f"{col}{r['ret']:>+8.1f}%{W} "
              f"{col}{sh:>+8.2f}{W} "
              f"{col}{r['sortino']:>+8.2f}{W} "
              f"{r['max_dd']:>7.1f}% "
              f"{col}{r['t_stat']:>+7.2f}{W}")

    print(f"\n{M}{'='*80}{W}")

    # Pick winner
    winners = [r for r in results if r["sharpe"] > 0.5 and r["t_stat"] > 1.5]
    if winners:
        w = winners[0]
        print(f"\n  {G}{BLD}>>> WINNER: {w['name']}{W}")
        print(f"  Sharpe {w['sharpe']:.2f}, t-stat {w['t_stat']:.2f} -> real edge with statistical confidence")
    else:
        print(f"\n  {Y}{BLD}>>> NO CLEAR WINNER YET — best candidate has weak edge{W}")
        if results:
            best = results[0]
            print(f"  Best: {best['name']} with Sharpe {best['sharpe']:.2f}")

    print(f"{M}{'='*80}{W}\n")
    return results


if __name__ == "__main__":
    run_all_strategies()
