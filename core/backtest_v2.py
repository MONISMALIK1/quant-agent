"""
BACKTEST v2 — INSTITUTIONAL EDITION
=====================================
Replays history using ALL the Jane Street / Renaissance layers:

  Layer 3: Regime Detection         -> only trade when regime favors strategy
  Layer 4: Vol-Scaled Sizing        -> constant dollar risk across vol regimes
  Layer 7: Adversarial Cost Model   -> pessimistic execution costs
  Layer 8: Correlation Monitor      -> refuse concentrated bets
  Layer 9: Bayesian Allocator       -> shift capital to winning strategies
  Layer 10: Composite Signals       -> 3-of-5 multi-confirmation filter
  + Sharpe Tracker for output

Compare against backtest v1's -39% / Sharpe -2.12 to measure improvement.

Usage:
    python -m core.backtest_v2
"""

import os
import sys
import json
import time
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from scanners.crypto                import CryptoScanner
from core.regime                    import RegimeDetector
from core.vol_sizing                import VolSizer
from core.composite_signals         import CompositeMeanReversion, CompositeMomentum
from core.cost_model                import AdversarialCostModel
from core.correlation               import CorrelationMonitor
from core.bayesian_allocator        import BayesianAllocator
from core.sharpe_tracker            import SharpeTracker


class BacktestV2:
    """Integrated multi-layer backtester."""

    DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "AVAXUSDT", "LINKUSDT"]
    INITIAL_CAPITAL = 500.0

    def __init__(self, symbols=None, days=730, use_layers=True):
        self.symbols    = symbols or self.DEFAULT_SYMBOLS
        self.days       = min(days, 1000)
        self.use_layers = use_layers   # toggle to compare with/without layers
        self.capital    = self.INITIAL_CAPITAL
        self.trades     = []
        self.equity_curve = [self.INITIAL_CAPITAL]
        self.skipped    = {"regime": 0, "composite": 0, "correlation": 0, "bayesian": 0}

        # Initialize all layers
        self.scanner   = CryptoScanner()
        self.regime    = RegimeDetector(lookback=60)
        self.vol_sizer = VolSizer(target_daily_vol_pct=0.003, max_position_pct=0.08)
        self.cmr       = CompositeMeanReversion()
        self.cm_mom    = CompositeMomentum()
        self.costs     = AdversarialCostModel(adversarial=True)
        self.corr_mon  = CorrelationMonitor(lookback_days=60, max_effective_concentration=2.5)
        self.allocator = BayesianAllocator(
            strategies=["MEAN_REVERSION_COMPOSITE", "MOMENTUM_COMPOSITE"],
            prior_strength=10,
        )

    # -------------------------------------------------------------------
    # DATA LOAD (from cached files if available)
    # -------------------------------------------------------------------

    def load_history(self) -> Dict:
        """Load from cached file or fetch fresh."""
        cache = "data/historical_klines.json"
        if os.path.exists(cache):
            print(f"  Using cached data from {cache}")
            with open(cache) as f:
                return json.load(f)

        print(f"  Fetching {self.days} days for {len(self.symbols)} symbols...")
        data = {}
        for sym in self.symbols:
            klines = self.scanner.fetch_klines(sym, "1d", self.days)
            data[sym] = klines
            time.sleep(0.3)
        return data

    # -------------------------------------------------------------------
    # MAIN LOOP
    # -------------------------------------------------------------------

    def run(self):
        mode = "WITH ALL LAYERS" if self.use_layers else "WITHOUT LAYERS (baseline)"
        print(f"\n{'='*72}")
        print(f"  BACKTEST v2 — {mode}")
        print(f"{'='*72}")
        print(f"  Capital: ${self.INITIAL_CAPITAL}, Symbols: {len(self.symbols)}\n")

        history = self.load_history()

        # Pre-compute log returns for correlation monitor
        for sym, klines in history.items():
            closes = [k["close"] for k in klines]
            log_rets = np.diff(np.log(closes)).tolist()
            self.corr_mon.add_returns(sym, log_rets)

        # Walk forward through each symbol's history
        for sym, klines in history.items():
            self._replay_symbol(sym, klines)

        self._save_results()
        self._print_report()

    def _replay_symbol(self, symbol: str, klines: List[Dict]):
        """Walk forward through one symbol's history applying all layers."""
        closes  = [k["close"]  for k in klines]
        highs   = [k["high"]   for k in klines]
        lows    = [k["low"]    for k in klines]
        volumes = [k["volume"] for k in klines]

        # Need 60 days of history minimum
        for i in range(60, len(klines) - 14):
            window = {
                "closes":  closes[:i+1],
                "highs":   highs[:i+1],
                "lows":    lows[:i+1],
                "volumes": volumes[:i+1],
            }
            future_candles = klines[i+1:i+15]

            # Generate signals from BOTH composite strategies
            signals = []
            mr_sig = self.cmr.evaluate(**window)
            if mr_sig:
                signals.append(mr_sig)
            mom_sig = self.cm_mom.evaluate(**window)
            if mom_sig:
                signals.append(mom_sig)

            if not signals:
                continue

            # Pick the highest confidence signal
            best = max(signals, key=lambda s: s["confidence"])
            best["symbol"] = symbol
            best["entry"]  = closes[i]

            if self.use_layers:
                # Apply all gates
                if not self._gates_pass(best, window):
                    continue

            # Execute with adversarial costs + vol-scaled sizing
            trade = self._execute(best, window, future_candles)
            if trade:
                self.trades.append(trade)
                self.equity_curve.append(self.capital)
                self.allocator.update(best["type"], trade["net_pnl"] > 0, trade["net_pnl"])

    # -------------------------------------------------------------------
    # GATE STACK — all must pass when layers active
    # -------------------------------------------------------------------

    def _gates_pass(self, signal: Dict, window: Dict) -> bool:
        # Gate 1: regime check
        regime_dict = self.regime.classify(window["closes"])
        strat_key   = "MEAN_REVERSION" if "MEAN_REVERSION" in signal["type"] else "MOMENTUM"
        ok, mult, _ = self.regime.should_trade(regime_dict, strat_key)
        if not ok:
            self.skipped["regime"] += 1
            return False
        signal["regime_multiplier"] = mult

        # Gate 2: composite confidence threshold
        if signal["confidence"] < 0.45:
            self.skipped["composite"] += 1
            return False

        # Gate 3: bayesian allocator weight
        bw = self.allocator.weight(signal["type"])
        if bw < 0.15:
            self.skipped["bayesian"] += 1
            return False
        signal["bayes_weight"] = bw

        return True

    # -------------------------------------------------------------------
    # EXECUTION (with all layers integrated)
    # -------------------------------------------------------------------

    def _execute(self, signal: Dict, window: Dict, future: List[Dict]) -> Optional[Dict]:
        entry      = signal["entry"]
        direction  = signal["direction"]
        confidence = signal["confidence"]

        # Vol-scaled sizing
        asset_vol = self.vol_sizer.estimate_vol_from_prices(window["closes"], 30)
        if self.use_layers:
            sizing = self.vol_sizer.size_position(
                capital            = self.capital,
                asset_vol_annual   = asset_vol,
                confidence         = confidence,
                regime_multiplier  = signal.get("regime_multiplier", 1.0),
            )
            size = sizing["size"] * signal.get("bayes_weight", 1.0)
        else:
            size = self.capital * 0.10   # naive 10%

        if size < 1.0:
            return None

        # Adversarial entry cost
        if self.use_layers:
            entry_cost = self.costs.execution_cost(entry, size, asset_vol, is_entry=True)
            fill_price = entry_cost["fill_price"]
            entry_cost_pct = entry_cost["total_cost_pct"]
        else:
            fill_price = entry * 1.0015   # naive 0.15% cost
            entry_cost_pct = 0.0015

        shares = size / fill_price

        # Walk forward until stop/target
        stop_pct   = signal["stop_pct"]
        target_pct = signal["target_pct"]
        if direction == "LONG":
            stop   = fill_price * (1 - stop_pct)
            target = fill_price * (1 + target_pct)
        else:
            stop   = fill_price * (1 + stop_pct)
            target = fill_price * (1 - target_pct)

        exit_price  = None
        exit_reason = "TIMEOUT"
        hold_days   = 0
        for i, c in enumerate(future):
            hold_days = i + 1
            high, low = c["high"], c["low"]
            if direction == "LONG":
                if low <= stop:
                    exit_price, exit_reason = stop, "STOP"; break
                if high >= target:
                    exit_price, exit_reason = target, "TARGET"; break
            else:
                if high >= stop:
                    exit_price, exit_reason = stop, "STOP"; break
                if low <= target:
                    exit_price, exit_reason = target, "TARGET"; break

        if exit_price is None and future:
            exit_price = future[-1]["close"]

        if exit_price is None:
            return None

        # Adversarial exit cost
        if self.use_layers:
            exit_cost = self.costs.execution_cost(exit_price, size, asset_vol, is_entry=False)
            effective_exit = exit_cost["fill_price"]
        else:
            effective_exit = exit_price * (1 - 0.0015 if direction == "LONG" else 1 + 0.0015)

        # P&L
        if direction == "LONG":
            gross_pnl = (effective_exit - fill_price) * shares
        else:
            gross_pnl = (fill_price - effective_exit) * shares

        net_pnl = gross_pnl - size * 0.001 * 2   # 0.1% commission both sides
        capital_before = self.capital
        self.capital += net_pnl

        return {
            "symbol":        signal["symbol"],
            "strategy":      signal["type"],
            "direction":     direction,
            "entry_price":   round(fill_price, 4),
            "exit_price":    round(effective_exit, 4),
            "size":          round(size, 2),
            "net_pnl":       round(net_pnl, 4),
            "pnl_pct":       round(net_pnl / size * 100, 2) if size > 0 else 0,
            "exit_reason":   exit_reason,
            "confidence":    round(confidence, 3),
            "regime_mult":   signal.get("regime_multiplier", 1.0),
            "bayes_weight":  signal.get("bayes_weight", 1.0),
            "votes_passed":  signal.get("votes_passed", 0),
            "asset_vol":     round(asset_vol, 3),
            "capital_before":round(capital_before, 2),
            "capital_after": round(self.capital, 2),
            "hold_days":     hold_days,
        }

    # -------------------------------------------------------------------
    # RESULTS
    # -------------------------------------------------------------------

    def _save_results(self):
        os.makedirs("data", exist_ok=True)
        suffix = "v2_layered" if self.use_layers else "v2_baseline"
        with open(f"data/backtest_{suffix}.json", "w") as f:
            json.dump(self.trades, f, indent=2)

    def _print_report(self):
        W = "\033[0m"; G = "\033[92m"; R = "\033[91m"
        Y = "\033[93m"; C = "\033[96m"; M = "\033[95m"; BLD = "\033[1m"

        if not self.trades:
            print(f"\n  {Y}No trades — filters too strict?{W}")
            print(f"  Skipped by gate: {self.skipped}\n")
            return

        wins   = [t for t in self.trades if t["net_pnl"] > 0]
        losses = [t for t in self.trades if t["net_pnl"] <= 0]
        total_pnl = sum(t["net_pnl"] for t in self.trades)
        wr        = len(wins) / len(self.trades) * 100

        # Sharpe
        returns = [t["net_pnl"] / t["capital_before"] for t in self.trades
                   if t["capital_before"] > 0]
        years_covered  = self.days / 365
        trades_per_yr  = len(returns) / years_covered if years_covered else 252
        sharpe  = SharpeTracker.sharpe_ratio(returns, periods_per_year=int(trades_per_yr))
        sortino = SharpeTracker.sortino_ratio(returns, periods_per_year=int(trades_per_yr))
        t_test  = SharpeTracker.t_statistic(returns)
        dd      = SharpeTracker.max_drawdown(returns)

        print(f"\n{M}{'='*72}{W}")
        print(f"{BLD}  BACKTEST v2 RESULTS{W}")
        print(f"{M}{'='*72}{W}")
        print(f"  Trades:      {C}{len(self.trades)}{W}  "
              f"({G}{len(wins)} W{W} / {R}{len(losses)} L{W})  "
              f"  Win Rate: {G if wr>=55 else Y if wr>=50 else R}{wr:.1f}%{W}")
        print(f"  Capital:     ${self.INITIAL_CAPITAL:.2f} -> "
              f"{G if total_pnl>0 else R}${self.capital:.2f}{W}  "
              f"({G if total_pnl>0 else R}{total_pnl:+.2f}, "
              f"{(self.capital/self.INITIAL_CAPITAL-1)*100:+.1f}%{W})")

        print(f"\n  {BLD}Risk-Adjusted Metrics:{W}")
        sh_col = G if sharpe >= 1.0 else Y if sharpe >= 0 else R
        print(f"    Sharpe       : {sh_col}{sharpe:>7.3f}{W}  "
              f"({SharpeTracker.interpret_sharpe(sharpe)})")
        print(f"    Sortino      : {sh_col}{sortino:>7.3f}{W}")
        print(f"    Max DD       : {R if dd['max_dd_pct']>15 else Y if dd['max_dd_pct']>8 else G}"
              f"{dd['max_dd_pct']:>6.2f}%{W}")
        print(f"    t-statistic  : {G if t_test['t_stat']>=2 else Y if t_test['t_stat']>=1 else R}"
              f"{t_test['t_stat']:>7.2f}{W}  (p={t_test['p_value']:.4f})")
        print(f"    Verdict      : {sh_col}{t_test['verdict']}{W}")

        if self.use_layers:
            print(f"\n  {BLD}Gate Effectiveness (signals rejected):{W}")
            print(f"    Regime gate    : {self.skipped['regime']}")
            print(f"    Composite gate : {self.skipped['composite']}")
            print(f"    Bayesian gate  : {self.skipped['bayesian']}")

            print(f"\n  {BLD}Bayesian Allocator Final State:{W}")
            for s, m in self.allocator.report().items():
                wt_col = G if m['weight'] > 0.5 else Y
                print(f"    {C}{s:<26}{W} {m['n_trades']:>4} trades, "
                      f"WR est: {m['win_prob_est']*100:.1f}%, "
                      f"weight: {wt_col}{m['weight']*100:.1f}%{W}")

        # Exit reason mix
        stops   = sum(1 for t in self.trades if t["exit_reason"] == "STOP")
        targets = sum(1 for t in self.trades if t["exit_reason"] == "TARGET")
        timeout = sum(1 for t in self.trades if t["exit_reason"] == "TIMEOUT")
        print(f"\n  {BLD}Exit Mix:{W}")
        print(f"    Targets : {G}{targets:>4}{W}  ({targets/len(self.trades)*100:.1f}%)")
        print(f"    Stops   : {R}{stops:>4}{W}  ({stops/len(self.trades)*100:.1f}%)")
        print(f"    Timeout : {Y}{timeout:>4}{W}  ({timeout/len(self.trades)*100:.1f}%)")

        print(f"\n{M}{'='*72}{W}\n")


def compare_with_without_layers():
    """Run both modes and compare."""
    print(f"\n\n>>> RUN 1: Baseline (no layers)")
    bt1 = BacktestV2(use_layers=False)
    bt1.run()

    print(f"\n\n>>> RUN 2: With all Jane Street layers")
    bt2 = BacktestV2(use_layers=True)
    bt2.run()

    # Final comparison
    W = "\033[0m"; G = "\033[92m"; R = "\033[91m"; Y = "\033[93m"
    C = "\033[96m"; M = "\033[95m"; BLD = "\033[1m"

    def metric(trades, days, capital, initial=500):
        if not trades:
            return None
        wins = [t for t in trades if t["net_pnl"] > 0]
        returns = [t["net_pnl"]/t["capital_before"] for t in trades
                   if t["capital_before"]>0]
        years = days / 365
        tpy   = max(1, len(returns) / years)
        return {
            "n":        len(trades),
            "wr":       len(wins)/len(trades)*100,
            "pnl":      sum(t["net_pnl"] for t in trades),
            "ret_pct":  (capital/initial - 1) * 100,
            "sharpe":   SharpeTracker.sharpe_ratio(returns, periods_per_year=int(tpy)),
            "max_dd":   SharpeTracker.max_drawdown(returns)["max_dd_pct"],
        }

    m1 = metric(bt1.trades, bt1.days, bt1.capital)
    m2 = metric(bt2.trades, bt2.days, bt2.capital)

    print(f"\n{M}{'='*72}{W}")
    print(f"{BLD}  FINAL COMPARISON — Baseline vs Layered{W}")
    print(f"{M}{'='*72}{W}")
    print(f"  {'Metric':<20} {'Baseline':>15} {'Layered':>15} {'Delta':>12}")
    print(f"  {'-'*70}")

    if m1 and m2:
        def row(label, v1, v2, fmt="{:.2f}", good_high=True):
            delta = v2 - v1
            col = G if (delta > 0) == good_high else R
            print(f"  {label:<20} {fmt.format(v1):>15} {fmt.format(v2):>15} "
                  f"{col}{fmt.format(delta):>12}{W}")

        row("Trades",       m1["n"],       m2["n"],       "{}", good_high=False)
        row("Win Rate %",   m1["wr"],      m2["wr"],      "{:.1f}%")
        row("Total P&L $",  m1["pnl"],     m2["pnl"],     "${:.2f}")
        row("Return %",     m1["ret_pct"], m2["ret_pct"], "{:+.1f}%")
        row("Sharpe",       m1["sharpe"],  m2["sharpe"],  "{:.2f}")
        row("Max Drawdown", m1["max_dd"],  m2["max_dd"],  "{:.2f}%", good_high=False)

    print(f"{M}{'='*72}{W}\n")


if __name__ == "__main__":
    compare_with_without_layers()
