"""
DASHBOARD & P&L TRACKER
========================
Real-time terminal dashboard showing:
- Current capital & total return
- Today's P&L
- Open positions
- Best opportunities found
- Risk status
- Performance metrics

Runs in your terminal. Updates every 60 seconds.
"""

import os
import time
from datetime import datetime
from typing import Dict, List, Optional


def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


def format_currency(amount: float, symbol: str = "$") -> str:
    color = "\033[92m" if amount >= 0 else "\033[91m"  # Green/Red
    reset = "\033[0m"
    return f"{color}{symbol}{amount:,.2f}{reset}"


def format_pct(pct: float) -> str:
    color = "\033[92m" if pct >= 0 else "\033[91m"
    reset = "\033[0m"
    sign  = "+" if pct >= 0 else ""
    return f"{color}{sign}{pct:.2f}%{reset}"


def format_status(status: str) -> str:
    if "OK" in status or "normal" in status.lower():
        return f"\033[92m{status}\033[0m"
    elif "CAUTION" in status or "caution" in status.lower():
        return f"\033[93m{status}\033[0m"
    else:
        return f"\033[91m{status}\033[0m"


class Dashboard:
    """
    Terminal dashboard for the quant agent.
    Shows everything you need at a glance.
    """

    def __init__(self, risk_engine=None, paper_sim=None):
        self.risk       = risk_engine
        self.paper      = paper_sim
        self.scan_results = {}
        self.last_update  = None
        self.agent_log    = []     # Last N agent actions
        self.MAX_LOG      = 10

    def update_scan_results(self, results: Dict):
        """Called by the agent after each scan."""
        self.scan_results = results
        self.last_update  = datetime.now()

    def log_action(self, action: str):
        """Log an agent action for display."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.agent_log.append(f"[{timestamp}] {action}")
        if len(self.agent_log) > self.MAX_LOG:
            self.agent_log.pop(0)

    def render(self):
        """Render the full dashboard to terminal."""
        clear_screen()

        width = 70
        now   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Header
        print("=" * width)
        print(f" QUANT AGENT DASHBOARD {now}")
        print("=" * width)

        # Capital Summary
        if self.risk:
            status = self.risk.portfolio_status()
            cap    = status["capital"]
            today  = status["today"]
            risk   = status["risk"]
            perf   = status["performance"]

            total_ret = cap["total_return"]
            daily_pnl = today["pnl"]

            print(f"\n CAPITAL")
            print(f" Current: {format_currency(cap['current'])}")
            print(f" Total Return: {format_pct(total_ret)}")
            print(f" Today's P&L: {format_currency(daily_pnl)} ({format_pct(today['pnl_pct'])})")
            print(f" Peak Capital: {format_currency(cap['peak'])}")

            print(f"\n RISK STATUS")
            print(f" System: {format_status(risk['status'])}")
            print(f" Drawdown: {risk['drawdown']:.2f}% / {risk['max_allowed']:.0f}% max")
            print(f" Daily Used: {abs(today['pnl_pct']):.2f}% / {risk['daily_limit']:.0f}% limit")
            print(f" Open Trades: {today['open_positions']}")

            print(f"\n PERFORMANCE")
            print(f" Sharpe Ratio: {perf['sharpe']}")
            print(f" Win Rate: {perf['win_rate']}")
            print(f" Total Trades: {perf['total_trades']}")
            print(f" Grade: {perf['grade']}")

        elif self.paper:
            # Show paper trading stats
            report = self.paper.performance_report()
            print(f"\n PAPER TRADING")
            print(f" Capital: {format_currency(report.get('capital', 0))}")
            print(f" Return: {format_pct(report.get('total_return_pct', 0))}")
            print(f" Win Rate: {report.get('win_rate', 0):.1f}%")
            print(f" Status: {report.get('graduation_msg', 'Running...')[:40]}")

        # Latest Scan Results
        print(f"\n LATEST OPPORTUNITIES")

        if self.scan_results:
            self._render_opportunities()
        else:
            print(" No scan results yet. Agent scanning...")

        # Agent Activity Log
        print(f"\n AGENT LOG")
        if self.agent_log:
            for i, entry in enumerate(self.agent_log[-5:]):  # Last 5
                connector = "" if i == len(self.agent_log[-5:]) - 1 else ""
                print(f"  {connector} {entry}")
        else:
            print(" Agent starting up...")

        # Paper Trading Mode Warning
        import config
        if config.PAPER_TRADING:
            print(f"\n \033[93m[WARN] PAPER TRADING MODE — No real money at risk\033[0m")
        else:
            print(f"\n \033[91mHALT LIVE TRADING MODE — Real money\033[0m")

        # Footer
        print("\n" + "=" * width)
        next_update = 60
        print(f" Next update in {next_update}s Press Ctrl+C to stop")
        print("=" * width)

    def _render_opportunities(self):
        """Render the top opportunities found in last scan."""
        shown = 0

        # Polymarket arb (safest, show first)
        poly = self.scan_results.get("polymarket", {})
        arbs = poly.get("sum_arbitrage", [])
        if arbs:
            best = arbs[0]
            print(f" \033[92m[ARB]\033[0m {best.get('question', '')[:40]}...")
            print(f" Return: {best.get('arb_pct', 0):.2f}% "
                  f"({best.get('annualized_return', 0):.0f}% ann.) "
                  f"Action: {best.get('action', '')}")
            shown += 1

        # Funding rate arb
        crypto = self.scan_results.get("crypto", {})
        funding = crypto.get("funding_rate_arb", [])
        if funding:
            best = funding[0]
            print(f" \033[94m[FUND]\033[0m {best.get('symbol', '')} "
                  f"{best.get('annualized_pct', 0):.1f}% APY "
                  f"{best.get('direction', '')}")
            shown += 1

        # Mean reversion
        mean_rev = crypto.get("mean_reversion", [])
        if mean_rev:
            best = mean_rev[0]
            print(f" \033[93m[REVT]\033[0m {best.get('symbol', '')} "
                  f"Z={best.get('zscore', 0):.2f} "
                  f"{best.get('direction', '')}")
            shown += 1

        # Mispriced polymarket
        mispriced = poly.get("mispriced_markets", [])
        if mispriced:
            best = mispriced[0]
            print(f" \033[95m[EDGE]\033[0m {best.get('question', '')[:40]}...")
            print(f" Edge: {best.get('edge', 0):.1%} "
                  f"Action: {best.get('direction', '')}")
            shown += 1

        if shown == 0:
            print(" No strong opportunities found in last scan")

    def render_startup(self):
        """Show startup screen."""
        clear_screen()
        print("""

                                                                  
              QUANT AGENT — STARTING UP
                                                                  
   Strategies:
     + Polymarket Sum Arbitrage (Risk: Near Zero)
     + Funding Rate Arbitrage (Risk: Low)
     + Crypto Mean Reversion (Risk: Medium)
     + Momentum Signals (Risk: Medium)
                                                                  
   Mode: PAPER TRADING (No real money at risk)
                                                                  
   Capital: $500 (simulated)
   Target: 10-20% monthly
   Max Loss: 2% per day, 8% total drawdown
                                                                  
   The agent will:
     → Scan all markets every 5 minutes
     → Find opportunities with edge > 3%
     → Size positions using Kelly Criterion
     → Monitor stops & take profits 24/7
     → Show you EVERY decision and WHY
                                                                  

        """)
        time.sleep(2)
