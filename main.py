"""
QUANT AGENT — MAIN ORCHESTRATOR
=================================
The brain. Runs all strategies, manages risk,
executes paper trades, and shows you everything.

Usage:
  python main.py              → Run the full agent
  python main.py --scan       → Single scan (no loop)
  python main.py --report     → Show performance report
  python main.py --math       → Demo the math formulas

This is your 24/7 passive trading agent.
"""

import sys
import time
import argparse
from datetime import datetime, date

# Internal modules
import config
from scanners.polymarket  import PolymarketScanner
from scanners.crypto      import CryptoScanner
from engine.risk          import RiskEngine
from paper_trading.simulator import PaperTradingSimulator
from dashboard.tracker    import Dashboard
from core.math_engine     import (
    kelly_binary_market, bayesian_update, calculate_zscore,
    hurst_exponent, garch_volatility_estimate, value_at_risk,
    performance_metrics, expected_value, momentum_signal
)


class QuantAgent:
    """
    The main agent. Orchestrates everything.

    Flow every cycle:
      1. Scan all markets
      2. Filter through risk engine
      3. Size positions with Kelly
      4. Execute (paper or live)
      5. Monitor open positions
      6. Update dashboard
      7. Sleep → repeat
    """

    SCAN_INTERVAL = 300    # 5 minutes between full scans
    STOP_CHECK_INTERVAL = 60   # 1 minute between stop-loss checks

    def __init__(self):
        print(" Initializing Quant Agent...")

        self.risk          = RiskEngine(capital=config.TOTAL_CAPITAL)
        self.paper         = PaperTradingSimulator(config.PAPER_CAPITAL)
        self.poly_scanner  = PolymarketScanner()
        self.crypto_scanner = CryptoScanner()
        self.dashboard     = Dashboard(
            risk_engine=self.risk,
            paper_sim=self.paper
        )

        self.last_scan_time = None
        self.last_stop_check = None
        self.scan_count     = 0
        self.today          = date.today()

        print(" [OK] All modules loaded")

    #
    # CORE LOOP
    #

    def run(self):
        """Main loop — runs forever until Ctrl+C."""
        self.dashboard.render_startup()

        print("\n  Starting agent loop...\n")
        self.dashboard.log_action("Agent started")

        try:
            while True:
                now = datetime.now()

                # Daily reset at midnight
                if date.today() != self.today:
                    self.today = date.today()
                    self.risk.new_day()
                    self.dashboard.log_action("New trading day started")

                # Full market scan every 5 minutes
                should_scan = (
                    self.last_scan_time is None or
                    (now - self.last_scan_time).seconds >= self.SCAN_INTERVAL
                )

                if should_scan:
                    self._run_scan_cycle()

                # Stop-loss check every minute
                should_check_stops = (
                    self.last_stop_check is None or
                    (now - self.last_stop_check).seconds >= self.STOP_CHECK_INTERVAL
                )

                if should_check_stops:
                    self._check_stops()

                # Render dashboard
                self.dashboard.render()

                # Sleep 30 seconds before next check
                time.sleep(30)

        except KeyboardInterrupt:
            print("\n\n [STOP] Agent stopped by user")
            self._show_final_report()

    #
    # SCAN CYCLE
    #

    def _run_scan_cycle(self):
        """Run all market scans and process opportunities."""
        self.scan_count += 1
        self.last_scan_time = datetime.now()
        self.dashboard.log_action(f"Scan #{self.scan_count} started")

        all_results = {}

        # Polymarket Scan
        try:
            poly_results = self.poly_scanner.full_scan()
            all_results["polymarket"] = poly_results

            # Process best Polymarket opportunities
            self._process_polymarket(poly_results)

        except Exception as e:
            self.dashboard.log_action(f"[WARN] Polymarket scan error: {str(e)[:40]}")

        # Crypto Scan
        try:
            crypto_results = self.crypto_scanner.full_scan()
            all_results["crypto"] = crypto_results

            # Process best crypto opportunities
            self._process_crypto(crypto_results)

        except Exception as e:
            self.dashboard.log_action(f"[WARN] Crypto scan error: {str(e)[:40]}")

        # Update dashboard
        self.dashboard.update_scan_results(all_results)
        self.dashboard.log_action(f"Scan #{self.scan_count} complete")

    #
    # OPPORTUNITY PROCESSING
    #

    def _process_polymarket(self, results: dict):
        """Evaluate and potentially trade Polymarket opportunities."""
        # Priority 1: Sum arbitrage (safest)
        for arb in results.get("sum_arbitrage", [])[:2]:
            self._evaluate_and_trade(arb, "polymarket")

        # Priority 2: Mispriced markets
        for opp in results.get("mispriced_markets", [])[:2]:
            if abs(opp.get("edge", 0)) >= config.MIN_EDGE_REQUIRED:
                self._evaluate_and_trade(opp, "polymarket")

    def _process_crypto(self, results: dict):
        """Evaluate and potentially trade crypto opportunities."""
        # Funding rate arb
        for opp in results.get("funding_rate_arb", [])[:1]:
            if opp.get("annualized_pct", 0) >= 15:
                self._evaluate_and_trade(opp, "crypto")

        # Mean reversion
        for opp in results.get("mean_reversion", [])[:1]:
            if abs(opp.get("zscore", 0)) >= 2.0:
                self._evaluate_and_trade(opp, "crypto")

    def _evaluate_and_trade(self, signal: dict, market: str):
        """
        Run signal through full risk pipeline.
        If approved, execute paper trade.
        """
        # Enrich signal with sizing
        opp_type = signal.get("type", "UNKNOWN")

        # Get Kelly size
        if opp_type in ("SUM_ARBITRAGE", "RESOLUTION_ARB"):
            win_prob    = 0.98   # Near certain for arb
            edge        = signal.get("arb_pct", 0) / 100
            market_price = signal.get("yes_price", 0.5)
        elif opp_type == "MISPRICING":
            win_prob    = signal.get("model_price", 0.5)
            edge        = abs(signal.get("edge", 0))
            market_price = signal.get("market_price", 0.5)
        elif opp_type == "FUNDING_RATE_ARB":
            win_prob    = 0.82
            edge        = abs(signal.get("funding_8h", 0)) / 100
            market_price = 0.5
        elif opp_type == "MEAN_REVERSION":
            win_prob    = 0.65
            edge        = min(abs(signal.get("zscore", 0)) * 0.03, 0.10)
            market_price = 0.5
        else:
            return

        # Calculate position size
        sizing = self.risk.calculate_position_size(
            market_type  = "binary" if market == "polymarket" else "continuous",
            edge         = edge,
            win_probability = win_prob,
            volatility   = signal.get("daily_vol", 0.20),
            market_price = market_price,
        )

        if sizing["verdict"] != "SIZED":
            return

        # Build enriched signal
        enriched = {
            **signal,
            "position_size": sizing["dollar_size"],
            "win_probability": win_prob,
            "edge":           edge,
            "stop_pct":       0.05,
            "target_pct":     edge * 2,
            "trade_price":    signal.get("yes_price", signal.get("trade_price",
                              signal.get("current_price", 1.0))),
        }

        # Risk validation
        approved, reason, adjusted = self.risk.validate_trade(enriched)

        if approved:
            # Execute paper trade
            result = self.paper.execute_trade(adjusted)
            if result.get("executed"):
                trade_id = result["trade_id"]
                self.risk.open_position(adjusted)
                self.dashboard.log_action(
                    f"[OK] Trade opened: {adjusted.get('symbol', opp_type)} "
                    f"${adjusted['position_size']:.0f} {adjusted.get('direction', '')}"
                )
            else:
                self.dashboard.log_action(f"[FAIL] Trade failed: {result.get('error', '')[:40]}")
        else:
            self.dashboard.log_action(f"[STOP] Rejected: {reason[:50]}")

    #
    # STOP LOSS MONITORING
    #

    def _check_stops(self):
        """Check all open positions against stop losses."""
        self.last_stop_check = datetime.now()

        if not self.paper.open:
            return

        # Get current prices for open positions
        current_prices = {}
        for trade_id, pos in self.paper.open.items():
            symbol = pos.get("symbol", "")
            if symbol and symbol.endswith("USDT"):
                price = self.crypto_scanner.fetch_price(symbol)
                if price:
                    current_prices[symbol] = price

        # Check risk engine stops
        triggers = self.risk.check_stop_losses(current_prices)

        for trigger in triggers:
            trade_id = trigger["trade_id"]
            symbol   = trigger["symbol"]
            price    = current_prices.get(symbol, 0)

            if price and trade_id in self.paper.open:
                self.paper.close_trade(trade_id, price, "STOP_LOSS")
                self.risk.close_position(trade_id, price, "STOP_LOSS")
                self.dashboard.log_action(
                    f"[STOP] Stop loss: {symbol} -{abs(trigger['loss_pct']):.2f}%"
                )

    #
    # SINGLE SCAN MODE
    #

    def run_single_scan(self):
        """Run one scan and show results. Good for testing."""
        print("\n  Running single market scan...\n")
        self._run_scan_cycle()
        self.paper.print_report()
        self._show_risk_status()

    def _show_risk_status(self):
        """Show current risk status."""
        status = self.risk.portfolio_status()
        print(f"\n RISK STATUS:")
        print(f"  Capital:   ${status['capital']['current']:.2f}")
        print(f"  Return:    {status['capital']['total_return']:+.2f}%")
        print(f"  Status:    {status['risk']['status']}")
        print(f"  Drawdown:  {status['risk']['drawdown']:.2f}%")

    def _show_final_report(self):
        """Show final summary when agent stops."""
        print("\n FINAL REPORT:")
        self.paper.print_report()
        self._show_risk_status()


#
# MATH DEMO — Shows all formulas with real examples
#

def demo_math():
    """Demonstrate all mathematical formulas with explanations."""
    print("\n" + "="*65)
    print(" QUANT MATH DEMO — All Formulas Explained")
    print("="*65)

    # 1. Kelly Criterion
    print("\n 1⃣ KELLY CRITERION (Position Sizing)")
    print(" " + ""*50)
    result = kelly_binary_market(
        your_probability=0.65,
        market_price=0.45,
        fraction=0.25
    )
    print(f"  Scenario: You think 65% chance, market says 45%")
    print(f"  {result['explanation']}")

    # 2. Bayesian Update
    print("\n 2⃣ BAYESIAN UPDATE (New Information)")
    print(" " + ""*50)
    result = bayesian_update(
        prior=0.60,
        likelihood_if_true=0.80,
        likelihood_if_false=0.30
    )
    print(f"  Scenario: 60% belief, strong confirming evidence arrives")
    print(f"  {result['explanation']}")

    # 3. Z-Score
    print("\n 3⃣ Z-SCORE (Mean Reversion Signal)")
    print(" " + ""*50)
    import random
    random.seed(42)
    prices = [100 + random.gauss(0, 2) for _ in range(28)] + [108.5]
    result = calculate_zscore(prices, lookback=20)
    print(f"  Scenario: Price jumped to ${prices[-1]:.1f} vs mean ${result['mean']:.1f}")
    print(f"  Z-Score: {result['zscore']:.2f} | Signal: {result['signal']}")

    # 4. Hurst Exponent
    print("\n 4⃣ HURST EXPONENT (Market Regime)")
    print(" " + ""*50)
    trending = [100 * (1.002 ** i) + random.gauss(0, 0.3) for i in range(100)]
    result   = hurst_exponent(trending)
    print(f"  Trending price series:")
    print(f"  H = {result['hurst']:.3f} | Regime: {result['regime']}")
    print(f"  Strategy: {result['strategy']}")

    # 5. Expected Value
    print("\n 5⃣ EXPECTED VALUE (Trade Filter)")
    print(" " + ""*50)
    result = expected_value(
        probability=0.60,
        payout_win=0.55,
        cost_lose=0.45,
        transaction_costs=0.002
    )
    print(f"  60% win prob, 55c win / 45c loss:")
    print(f"  {result['explanation']}")
    print(f"  Verdict: {result['verdict']}")

    # 6. GARCH Volatility
    print("\n 6⃣ GARCH VOLATILITY FORECAST")
    print(" " + ""*50)
    returns = [random.gauss(0.0005, 0.02) for _ in range(60)]
    result  = garch_volatility_estimate(returns)
    print(f"  {result['explanation']}")
    print(f"  Sizing multiplier: {result['sizing_multiplier']}x")

    # 7. VaR
    print("\n 7⃣ VALUE AT RISK")
    print(" " + ""*50)
    result = value_at_risk(500, returns, confidence=0.95)
    print(f"  {result['explanation']}")

    print("\n" + "="*65)
    print("  All formulas working. Run 'python main.py' to start the agent.")
    print("="*65 + "\n")


#
# ENTRY POINT
#

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quant Trading Agent")
    parser.add_argument("--scan",   action="store_true", help="Single scan only")
    parser.add_argument("--report", action="store_true", help="Show performance report")
    parser.add_argument("--math",   action="store_true", help="Demo all math formulas")
    args = parser.parse_args()

    if args.math:
        demo_math()

    elif args.report:
        sim = PaperTradingSimulator()
        sim.print_report()

    elif args.scan:
        agent = QuantAgent()
        agent.run_single_scan()

    else:
        # Full agent loop
        agent = QuantAgent()
        agent.run()
