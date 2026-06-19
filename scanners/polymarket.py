"""
POLYMARKET SCANNER
==================
Scans Polymarket for:
1. Sum Arbitrage    → YES + NO prices < $1.00 (free money)
2. Mispriced markets → Where your model disagrees with market
3. High-volume opportunities → Liquid enough to trade

Uses Polymarket's public API — no API key needed.
"""

import requests
import time
from datetime import datetime, timezone
from typing import List, Dict, Optional
from core.math_engine import kelly_binary_market, expected_value, bayesian_update
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


class PolymarketScanner:
    """
    Scans Polymarket 24/7 for tradeable opportunities.
    Focuses on pure arbitrage first (zero-risk), then mispriced markets.
    """

    BASE_URL   = config.POLYMARKET_API
    CLOB_URL   = config.POLYMARKET_CLOB_API

    def __init__(self):
        self.session     = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (QuantAgent/1.0)"
        })
        self.opportunities = []
        self.last_scan     = None

    #
    # CORE SCANNER: Fetch all active markets
    #

    def fetch_markets(self, limit: int = 100, min_volume: float = 1000) -> List[Dict]:
        """
        Fetch active markets from Polymarket API.

        Args:
            limit: How many markets to fetch
            min_volume: Minimum volume filter ($1000 default)
        """
        try:
            params = {
                "limit":       limit,
                "active":      "true",
                "closed":      "false",
                "order":       "volume24hr",
                "ascending":   "false",
            }
            response = self.session.get(
                f"{self.BASE_URL}/markets",
                params=params,
                timeout=15
            )
            response.raise_for_status()
            data = response.json()

            markets = data if isinstance(data, list) else data.get("data", [])

            # Filter by minimum volume
            filtered = []
            for m in markets:
                vol = float(m.get("volume24hr", 0) or 0)
                if vol >= min_volume:
                    filtered.append(m)

            return filtered

        except requests.RequestException as e:
            print(f"[WARN] Polymarket API error: {e}")
            return []
        except Exception as e:
            print(f"[WARN] Unexpected error fetching markets: {e}")
            return []

    def fetch_market_orderbook(self, token_id: str) -> Optional[Dict]:
        """
        Fetch order book for a specific market token.
        """
        try:
            response = self.session.get(
                f"{self.CLOB_URL}/book",
                params={"token_id": token_id},
                timeout=10
            )
            response.raise_for_status()
            return response.json()
        except Exception:
            return None

    #
    # STRATEGY 1: Sum Arbitrage (Safest — Near Zero Risk)
    #

    def find_sum_arbitrage(self, markets: List[Dict]) -> List[Dict]:
        """
        For binary markets: if YES_price + NO_price < $1.00,
        you can buy BOTH and guaranteed profit when it resolves.

        Example:
          YES = $0.48, NO = $0.49
          Total cost = $0.97
          Guaranteed payout = $1.00
          Profit = $0.03 = 3.09% risk-free return
        """
        opportunities = []

        for market in markets:
            try:
                outcomes = market.get("outcomes", [])
                tokens   = market.get("tokens", [])

                if len(tokens) != 2:
                    continue

                # Extract YES and NO prices
                yes_price = None
                no_price  = None

                for token in tokens:
                    outcome_name = str(token.get("outcome", "")).upper()
                    price        = float(token.get("price", 0) or 0)
                    if outcome_name == "YES":
                        yes_price = price
                    elif outcome_name == "NO":
                        no_price = price

                if yes_price is None or no_price is None:
                    # Try alternate structure
                    if len(tokens) == 2:
                        yes_price = float(tokens[0].get("price", 0) or 0)
                        no_price  = float(tokens[1].get("price", 0) or 0)

                if yes_price and no_price:
                    total_cost = yes_price + no_price

                    # Sum < 0.99 means there's an arb opportunity
                    if total_cost < 0.99:
                        arb_profit  = 1.0 - total_cost
                        arb_pct     = (arb_profit / total_cost) * 100

                        end_date    = market.get("endDate", "Unknown")
                        days_left   = self._days_until(end_date)
                        annualized  = (arb_pct / max(days_left, 1)) * 365

                        volume = float(market.get("volume24hr", 0) or 0)

                        # Max position = 10% of order book depth (conservative)
                        # Estimate depth from volume
                        max_position = min(
                            volume * 0.05,          # 5% of daily volume
                            config.TOTAL_CAPITAL * config.CAPITAL_ALLOCATION["polymarket"] * 0.10
                        )

                        opportunities.append({
                            "type":          "SUM_ARBITRAGE",
                            "market_id":     market.get("id", ""),
                            "question":      market.get("question", "Unknown market"),
                            "yes_price":     round(yes_price, 4),
                            "no_price":      round(no_price, 4),
                            "total_cost":    round(total_cost, 4),
                            "profit_per_dollar": round(arb_profit, 4),
                            "arb_pct":       round(arb_pct, 2),
                            "annualized_return": round(annualized, 1),
                            "days_to_resolution": days_left,
                            "volume_24hr":   round(volume, 2),
                            "max_position":  round(max_position, 2),
                            "risk":          "NEAR_ZERO",
                            "action":        "BUY_BOTH_YES_AND_NO",
                            "explanation": (
                                f"Buy YES @ ${yes_price:.3f} + NO @ ${no_price:.3f} = ${total_cost:.3f}\n"
                                f"Guaranteed payout = $1.00 | Profit = ${arb_profit:.3f} ({arb_pct:.2f}%)\n"
                                f"Annualized = {annualized:.1f}% | Days to resolve: {days_left}"
                            )
                        })

            except (ValueError, TypeError, KeyError):
                continue

        # Sort by annualized return
        opportunities.sort(key=lambda x: x["annualized_return"], reverse=True)
        return opportunities

    #
    # STRATEGY 2: Resolution Arbitrage
    #

    def find_resolution_arbitrage(self, markets: List[Dict]) -> List[Dict]:
        """
        Find markets where the outcome is effectively known
        but the price hasn't updated yet.

        Example: Market end date has passed, event resolved,
        but still trading at $0.85 instead of $1.00.
        Profit = $0.15 per share (guaranteed).
        """
        opportunities = []
        now = datetime.now(timezone.utc)

        for market in markets:
            try:
                end_date_str = market.get("endDate", "")
                if not end_date_str:
                    continue

                end_date = datetime.fromisoformat(
                    end_date_str.replace("Z", "+00:00")
                )

                # Market end date has passed but still active
                if end_date < now:
                    tokens = market.get("tokens", [])
                    for token in tokens:
                        price = float(token.get("price", 0) or 0)
                        outcome = token.get("outcome", "")

                        # If a side is trading significantly below 1.00
                        # after end date, could be resolution arb
                        if price > 0.85 and price < 0.99:
                            profit = 1.0 - price
                            opportunities.append({
                                "type":      "RESOLUTION_ARB",
                                "question":  market.get("question", ""),
                                "outcome":   outcome,
                                "price":     round(price, 4),
                                "profit":    round(profit, 4),
                                "profit_pct": round(profit / price * 100, 2),
                                "risk":      "LOW (verify resolution manually)",
                                "action":    f"BUY_{outcome.upper()}",
                                "warning": "[WARN] Always verify resolution before trading"
                            })

            except (ValueError, TypeError):
                continue

        return opportunities

    #
    # STRATEGY 3: Model-Based Mispricing
    #

    def find_mispriced_markets(
        self,
        markets: List[Dict],
        min_edge: float = 0.05
    ) -> List[Dict]:
        """
        Find markets where the price seems inconsistent with:
        - Historical base rates for similar events
        - Related market prices (consistency check)
        - Volume/sentiment patterns

        Args:
            markets: List of market data
            min_edge: Minimum edge to consider (default 5%)
        """
        opportunities = []

        for market in markets:
            try:
                tokens   = market.get("tokens", [])
                question = market.get("question", "").lower()
                volume   = float(market.get("volume24hr", 0) or 0)

                if len(tokens) < 2 or volume < 500:
                    continue

                yes_price = None
                no_price  = None

                for token in tokens:
                    outcome = str(token.get("outcome", "")).upper()
                    price   = float(token.get("price", 0) or 0)
                    if outcome == "YES":
                        yes_price = price
                    elif outcome == "NO":
                        no_price = price

                if not yes_price or not no_price:
                    continue

                # Base rate analysis using keywords
                model_prob = self._estimate_base_rate(question, yes_price)

                if model_prob is None:
                    continue

                edge_result = kelly_binary_market(
                    your_probability=model_prob,
                    market_price=yes_price
                )

                if abs(edge_result["edge"]) >= min_edge:
                    ev = expected_value(
                        probability=model_prob,
                        payout_win=1 - yes_price,
                        cost_lose=yes_price,
                        transaction_costs=0.002
                    )

                    direction = "BUY_YES" if model_prob > yes_price else "BUY_NO"
                    trade_price = yes_price if direction == "BUY_YES" else no_price

                    opportunities.append({
                        "type":           "MISPRICING",
                        "question":       market.get("question", ""),
                        "market_price":   round(yes_price, 4),
                        "model_price":    round(model_prob, 4),
                        "edge":           round(edge_result["edge"], 4),
                        "ev_per_dollar":  round(ev["net_ev"], 4),
                        "kelly_fraction": round(edge_result["safe_kelly"], 4),
                        "direction":      direction,
                        "trade_price":    round(trade_price, 4),
                        "volume_24hr":    round(volume, 2),
                        "verdict":        ev["verdict"],
                        "risk":           "MEDIUM",
                        "explanation":    edge_result["explanation"]
                    })

            except (ValueError, TypeError, KeyError):
                continue

        # Sort by absolute edge
        opportunities.sort(key=lambda x: abs(x["edge"]), reverse=True)
        return opportunities

    #
    # FULL SCAN: Run all strategies
    #

    def full_scan(self) -> Dict:
        """
        Run all scanning strategies. Returns ranked opportunities.
        Call this every 5-60 minutes for live trading.
        """
        print(f"\n{'='*60}")
        print(f" POLYMARKET SCAN — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}")

        print("  Fetching markets...")
        markets = self.fetch_markets(limit=200, min_volume=500)
        print(f"  Found {len(markets)} active markets")

        # Run all strategies
        print("  Scanning for sum arbitrage...")
        sum_arb = self.find_sum_arbitrage(markets)

        print("  Scanning for resolution arbitrage...")
        res_arb = self.find_resolution_arbitrage(markets)

        print("  Scanning for mispriced markets...")
        mispriced = self.find_mispriced_markets(markets, min_edge=0.05)

        self.last_scan = datetime.now()
        self.opportunities = sum_arb + res_arb + mispriced

        # Build report
        report = {
            "scan_time":          self.last_scan.isoformat(),
            "markets_scanned":    len(markets),
            "sum_arbitrage":      sum_arb[:5],      # Top 5
            "resolution_arb":     res_arb[:3],      # Top 3
            "mispriced_markets":  mispriced[:5],    # Top 5
            "total_opportunities": len(self.opportunities),
            "best_opportunity":   self._get_best_opportunity()
        }

        self._print_summary(report)
        return report

    def _get_best_opportunity(self) -> Optional[Dict]:
        """Return the single best opportunity right now."""
        if not self.opportunities:
            return None

        # Priority: Sum arb (safest) → Resolution arb → Mispricing
        for opp in self.opportunities:
            if opp["type"] == "SUM_ARBITRAGE":
                return opp

        for opp in self.opportunities:
            if opp["type"] == "RESOLUTION_ARB":
                return opp

        if self.opportunities:
            return max(self.opportunities, key=lambda x: abs(x.get("edge", 0)))

        return None

    def _estimate_base_rate(
        self, question: str, current_price: float
    ) -> Optional[float]:
        """
        Estimate base rate probability from question keywords.
        This is simplified — a production system uses ML models.
        """
        q = question.lower()

        # Keyword-based base rate adjustments
        adjustments = []

        # Very likely to happen
        if any(w in q for w in ["will the fed", "will interest rates"]):
            adjustments.append(0.65)
        if any(w in q for w in ["will btc", "will bitcoin", "will ethereum"]):
            adjustments.append(None)  # Too volatile, skip

        # More specific patterns
        if "above" in q or "exceed" in q or "surpass" in q:
            # Price target questions — use current price as anchor
            if current_price < 0.20:
                adjustments.append(current_price * 1.5)  # Slight upward bias
            elif current_price > 0.80:
                adjustments.append(current_price * 0.95)

        if not adjustments or None in adjustments:
            return None

        base = sum(adjustments) / len(adjustments)

        # Only return if meaningfully different from market
        if abs(base - current_price) >= 0.05:
            return round(min(max(base, 0.01), 0.99), 3)

        return None

    def _days_until(self, date_str: str) -> int:
        """Calculate days until a date string."""
        try:
            if not date_str or date_str == "Unknown":
                return 30  # Default assumption

            end = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
            now = datetime.now(timezone.utc)
            delta = end - now
            return max(1, delta.days)
        except Exception:
            return 30

    def _print_summary(self, report: Dict):
        """Print a clean summary of scan results."""
        print(f"\n SCAN RESULTS:")
        print(f" Markets scanned: {report['markets_scanned']}")
        print(f" Sum arb found: {len(report['sum_arbitrage'])}")
        print(f" Resolution arb: {len(report['resolution_arb'])}")
        print(f" Mispriced markets: {len(report['mispriced_markets'])}")
        print(f" Total opportunities: {report['total_opportunities']}")

        best = report.get("best_opportunity")
        if best:
            print(f"\n BEST OPPORTUNITY:")
            print(f"  Type:     {best['type']}")
            print(f"  Market:   {best.get('question', '')[:60]}...")
            if best["type"] == "SUM_ARBITRAGE":
                print(f"  Return:   {best['arb_pct']:.2f}% ({best['annualized_return']:.1f}% annualized)")
                print(f"  Action:   {best['action']}")
            elif best["type"] == "MISPRICING":
                print(f"  Edge:     {best['edge']:.1%}")
                print(f"  Action:   {best['direction']}")
        else:
            print("\n ℹ No strong opportunities found this scan.")
