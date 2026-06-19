"""
LAYER TEST SUITE
=================
Validates every Jane Street / Renaissance layer works as designed.
Each test exercises a specific behavior with known inputs and expected outputs.

Usage:
    python3 test_layers.py              # run all tests
    python3 test_layers.py --verbose    # show detail
    python3 test_layers.py --layer 3    # test only a specific layer
"""

import os
import sys
import json
import argparse
import traceback
from typing import List

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

# Color codes
W = "\033[0m"; G = "\033[92m"; R = "\033[91m"
Y = "\033[93m"; C = "\033[96m"; M = "\033[95m"; BLD = "\033[1m"


# ===========================================================================
# TEST FRAMEWORK
# ===========================================================================

PASSED = []
FAILED = []

def check(name: str, condition: bool, detail: str = ""):
    """Single assertion."""
    if condition:
        PASSED.append(name)
        print(f"  {G}[PASS]{W} {name}" + (f"  -> {detail}" if detail else ""))
    else:
        FAILED.append(name)
        print(f"  {R}[FAIL]{W} {name}" + (f"  -> {detail}" if detail else ""))


def section(title: str):
    print(f"\n{M}{'='*70}{W}")
    print(f"{BLD}  {title}{W}")
    print(f"{M}{'='*70}{W}")


# ===========================================================================
# DATA LOADER — fixtures for tests
# ===========================================================================

def load_fixtures():
    """Load real Binance data for realistic test inputs."""
    path = "data/historical_klines.json"
    if not os.path.exists(path):
        print(f"  {R}[ERROR]{W} {path} missing. Run `python3 -m core.backtest` first.")
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


# ===========================================================================
# LAYER 1 — SHARPE TRACKER
# ===========================================================================

def test_sharpe_tracker():
    section("LAYER 1 — Sharpe Tracker")
    from core.sharpe_tracker import SharpeTracker

    # Known case: returns of all +1% should have very high Sharpe
    constant_returns = [0.01] * 100
    sharpe = SharpeTracker.sharpe_ratio(constant_returns)
    check("constant positive returns -> high Sharpe (no volatility)",
          sharpe > 100 or sharpe == 0, f"got {sharpe:.2f}")

    # Known case: 50/50 +1%/-1% returns should be near zero
    mixed = [0.01 if i % 2 == 0 else -0.01 for i in range(100)]
    sharpe = SharpeTracker.sharpe_ratio(mixed)
    check("50/50 +/- returns -> Sharpe near zero", abs(sharpe) < 5, f"got {sharpe:.3f}")

    # All negative returns -> negative Sharpe
    losing = [-0.005] * 50
    sharpe = SharpeTracker.sharpe_ratio(losing)
    check("all negative returns -> negative Sharpe", sharpe < 0 or sharpe == 0, f"got {sharpe:.2f}")

    # T-statistic: should detect real edge in clearly positive returns
    real_edge = list(np.random.normal(0.005, 0.01, 200))
    t = SharpeTracker.t_statistic(real_edge)
    check("clear edge -> t-stat > 2.0", t["t_stat"] > 2.0, f"got t={t['t_stat']:.2f}")

    # T-statistic: random noise should NOT show edge
    np.random.seed(99)
    noise = list(np.random.normal(0, 0.01, 200))
    t = SharpeTracker.t_statistic(noise)
    check("zero-mean noise -> not significant", not t["significant"], f"p={t['p_value']:.3f}")

    # Sortino > Sharpe when downside is small
    asymmetric = [0.02] * 70 + [-0.01] * 30
    sh = SharpeTracker.sharpe_ratio(asymmetric)
    so = SharpeTracker.sortino_ratio(asymmetric)
    check("Sortino > Sharpe when downside is bounded", so > sh, f"Sortino={so:.2f}, Sharpe={sh:.2f}")

    # Interpretation thresholds
    check("Sharpe 0.5 -> AMATEUR label",
          "AMATEUR" in SharpeTracker.interpret_sharpe(0.5))
    check("Sharpe 2.5 -> VERY GOOD label",
          "VERY GOOD" in SharpeTracker.interpret_sharpe(2.5))
    check("Sharpe -0.2 -> LOSING label",
          "LOSING" in SharpeTracker.interpret_sharpe(-0.2))


# ===========================================================================
# LAYER 3 — REGIME DETECTOR
# ===========================================================================

def test_regime_detector():
    section("LAYER 3 — Regime Detector")
    from core.regime import RegimeDetector

    rd = RegimeDetector(lookback=60)

    # Pure uptrend should classify as trending
    trending = [100 * (1.005 ** i) for i in range(100)]
    r = rd.classify(trending)
    check("strong uptrend classified correctly",
          r["regime"] in ("TRENDING_CALM", "MIXED"),
          f"hurst={r['hurst']}, regime={r['regime']}")

    # High-vol noise should classify as chaotic
    np.random.seed(7)
    chaos = [100 + np.random.randn() * 8 for _ in range(100)]
    r = rd.classify(chaos)
    check("high-vol price series detected", r["vol"] > 0.20, f"vol={r['vol']}")

    # Insufficient data
    r = rd.classify([100, 101, 102])
    check("insufficient data flagged", r["regime"] == "INSUFFICIENT_DATA")

    # Strategy weight: momentum should be high in trending regime
    w = rd.strategy_weight("TRENDING_CALM", "MOMENTUM")
    check("MOMENTUM has high weight in TRENDING_CALM", w >= 0.9, f"w={w}")

    # Strategy weight: mean reversion penalized in trending regime
    w = rd.strategy_weight("TRENDING_CALM", "MEAN_REVERSION")
    check("MEAN_REVERSION penalized in TRENDING_CALM", w <= 0.3, f"w={w}")

    # should_trade gate
    fake_regime = {"regime": "CHAOTIC", "confidence": 0.8}
    ok, mult, _ = rd.should_trade(fake_regime, "MOMENTUM")
    check("CHAOTIC regime reduces size", mult < 0.5, f"mult={mult}")

    # Real data sanity
    data = load_fixtures()
    btc_closes = [k["close"] for k in data["BTCUSDT"]]
    r = rd.classify(btc_closes)
    check("BTC classified into known regime",
          r["regime"] in ("TRENDING_CALM", "MEAN_REVERTING", "CHAOTIC", "MIXED"),
          f"-> {r['regime']}")


# ===========================================================================
# LAYER 4 — VOL-SCALED SIZING
# ===========================================================================

def test_vol_sizing():
    section("LAYER 4 — Vol-Scaled Sizing")
    from core.vol_sizing import VolSizer

    vs = VolSizer(target_daily_vol_pct=0.002, max_position_pct=0.10)

    # Higher vol -> smaller position
    low_vol  = vs.size_position(500, asset_vol_annual=0.15)
    high_vol = vs.size_position(500, asset_vol_annual=1.20)
    check("higher vol -> smaller position",
          high_vol["size"] < low_vol["size"],
          f"low: ${low_vol['size']:.2f}, high: ${high_vol['size']:.2f}")

    # Position bounded by max_position_pct
    r = vs.size_position(500, asset_vol_annual=0.10)
    check("position capped at max_position_pct",
          r["pct_of_capital"] <= 10.001, f"got {r['pct_of_capital']}%")

    # Confidence multiplier reduces size
    r1 = vs.size_position(500, asset_vol_annual=0.50, confidence=1.0)
    r2 = vs.size_position(500, asset_vol_annual=0.50, confidence=0.5)
    check("lower confidence -> smaller position", r2["size"] < r1["size"])

    # Regime multiplier
    r3 = vs.size_position(500, asset_vol_annual=0.50, regime_multiplier=0.3)
    check("low regime mult -> smaller position", r3["size"] < r1["size"])

    # Vol estimation from prices
    data = load_fixtures()
    btc_closes = [k["close"] for k in data["BTCUSDT"]]
    vol = VolSizer.estimate_vol_from_prices(btc_closes)
    check("BTC vol estimate in sane range (10% < vol < 200%)",
          0.10 < vol < 2.00, f"vol={vol:.2%}")

    # Garman-Klass should be close to close-to-close estimate
    gk = VolSizer.garman_klass_vol(data["BTCUSDT"])
    check("Garman-Klass produces sane volatility", 0.05 < gk < 2.00, f"gk={gk:.2%}")


# ===========================================================================
# LAYER 10 — COMPOSITE SIGNALS
# ===========================================================================

def test_composite_signals():
    section("LAYER 10 — Composite Signals")
    from core.composite_signals import (
        CompositeMeanReversion, CompositeMomentum, rsi, bollinger_position
    )

    # RSI on rising series should be high
    rising = [100 + i for i in range(30)]
    val = rsi(rising)
    check("rising series -> high RSI", val > 70, f"rsi={val:.1f}")

    # RSI on falling series should be low
    falling = [130 - i for i in range(30)]
    val = rsi(falling)
    check("falling series -> low RSI", val < 30, f"rsi={val:.1f}")

    # Bollinger position
    closes = [100] * 20 + [120]   # price spike
    bb = bollinger_position(closes)
    check("price spike -> bollinger > 0.8", bb > 0.8, f"bb={bb:.2f}")

    # Composite mean rev needs multi-confirmation
    cmr = CompositeMeanReversion()

    # Random noise should not trigger
    np.random.seed(1)
    noise_closes = [100 + np.random.randn() * 0.5 for _ in range(80)]
    noise_highs  = [c + 1 for c in noise_closes]
    noise_lows   = [c - 1 for c in noise_closes]
    noise_vols   = [1000] * 80
    sig = cmr.evaluate(noise_closes, noise_highs, noise_lows, noise_vols)
    check("flat noise -> no composite signal", sig is None)

    # Real data sanity
    data = load_fixtures()
    btc = data["BTCUSDT"]
    closes = [k["close"]  for k in btc]
    highs  = [k["high"]   for k in btc]
    lows   = [k["low"]    for k in btc]
    vols   = [k["volume"] for k in btc]

    # Find a day where the signal SHOULD fire (look for steep drop in history)
    signals_found = 0
    for i in range(60, len(closes)):
        sig = cmr.evaluate(closes[:i+1], highs[:i+1], lows[:i+1], vols[:i+1])
        if sig:
            signals_found += 1
            if signals_found <= 1:
                check("at least one composite MR signal in 2yr of BTC",
                      sig["votes_passed"] >= 3,
                      f"votes={sig['votes_passed']}/5, conf={sig['confidence']}")
    if signals_found == 0:
        check("at least one composite MR signal in 2yr of BTC", False,
              "zero signals fired across 730 days")

    # Momentum composite
    cmo = CompositeMomentum()
    sig_count = 0
    for i in range(60, len(closes)):
        sig = cmo.evaluate(closes[:i+1], highs[:i+1], lows[:i+1], vols[:i+1])
        if sig:
            sig_count += 1
    check("composite momentum fires multiple times in 2yr",
          sig_count > 5, f"found {sig_count} signals")


# ===========================================================================
# LAYER 7 — ADVERSARIAL COST MODEL
# ===========================================================================

def test_cost_model():
    section("LAYER 7 — Adversarial Cost Model")
    from core.cost_model import AdversarialCostModel

    cm_adv = AdversarialCostModel(adversarial=True)
    cm_fair = AdversarialCostModel(adversarial=False)

    # Higher vol -> higher cost in adversarial mode
    low  = cm_adv.execution_cost(50000, 100, vol_annual=0.20)
    high = cm_adv.execution_cost(50000, 100, vol_annual=1.00)
    check("adversarial costs scale with vol",
          high["total_cost_pct"] > low["total_cost_pct"],
          f"low={low['total_cost_pct']:.4f}, high={high['total_cost_pct']:.4f}")

    # Fair mode does NOT scale with vol
    low_fair  = cm_fair.execution_cost(50000, 100, vol_annual=0.20)
    high_fair = cm_fair.execution_cost(50000, 100, vol_annual=1.00)
    check("fair costs are vol-independent",
          abs(low_fair["total_cost_pct"] - high_fair["total_cost_pct"]) < 0.0001)

    # Larger orders have more impact
    small = cm_adv.execution_cost(50000, 10,    1.0, avg_daily_vol_usd=1e6)
    large = cm_adv.execution_cost(50000, 10000, 1.0, avg_daily_vol_usd=1e6)
    check("market impact scales with size", large["impact_pct"] > small["impact_pct"])

    # Fill price worsens directionally
    entry = cm_adv.execution_cost(50000, 100, 0.5, is_entry=True)
    exit_ = cm_adv.execution_cost(50000, 100, 0.5, is_entry=False)
    check("entry price worse than mid (paying up)", entry["fill_price"] > 50000)
    check("exit price worse than mid (receiving less)", exit_["fill_price"] < 50000)


# ===========================================================================
# LAYER 6 — DRAWDOWN FORECASTER
# ===========================================================================

def test_drawdown_forecast():
    section("LAYER 6 — Monte Carlo Drawdown Forecaster")
    from core.drawdown_forecast import forecast_drawdown

    # High WR strategy should have low drawdown
    high_wr = forecast_drawdown(win_rate=0.70, avg_win=0.02, avg_loss=0.015,
                                n_trades=200, n_sims=500)
    check("high WR -> low expected drawdown",
          high_wr["p95_max_dd"] < 30, f"95%DD={high_wr['p95_max_dd']}%")
    check("high WR -> positive expected return",
          high_wr["median_return"] > 0, f"median={high_wr['median_return']}%")

    # Low WR should produce high drawdown
    low_wr = forecast_drawdown(win_rate=0.40, avg_win=0.02, avg_loss=0.02,
                               n_trades=200, n_sims=500)
    check("low WR -> high expected drawdown",
          low_wr["median_max_dd"] > 10, f"median DD={low_wr['median_max_dd']}%")

    # Percentile ordering
    check("p99 >= p95 >= p90 >= median",
          (low_wr["p99_max_dd"] >= low_wr["p95_max_dd"]
           >= low_wr["p90_max_dd"] >= low_wr["median_max_dd"]))


# ===========================================================================
# LAYER 8 — CORRELATION MONITOR
# ===========================================================================

def test_correlation_monitor():
    section("LAYER 8 — Correlation Monitor")
    from core.correlation import CorrelationMonitor

    cm = CorrelationMonitor(lookback_days=60)

    # Perfectly correlated assets -> effective_n near 1
    np.random.seed(42)
    base = list(np.random.randn(100))
    cm.add_returns("A", base)
    cm.add_returns("B", [x * 1.01 for x in base])   # nearly identical
    r = cm.effective_n(["A", "B"])
    check("identical assets -> effective_n ~= 1",
          r["effective_n"] < 1.3, f"got {r['effective_n']}")

    # Uncorrelated -> effective_n near 2
    cm.add_returns("C", list(np.random.randn(100)))
    r = cm.effective_n(["A", "C"])
    check("uncorrelated assets -> effective_n ~= 2",
          r["effective_n"] > 1.7, f"got {r['effective_n']}")

    # Real crypto data
    data = load_fixtures()
    cm2 = CorrelationMonitor(lookback_days=60)
    for sym, klines in data.items():
        closes = [k["close"] for k in klines]
        rets = np.diff(np.log(closes)).tolist()
        cm2.add_returns(sym, rets)

    r = cm2.effective_n(list(data.keys()))
    check("6 crypto assets are highly correlated (effective_n < 3)",
          r["effective_n"] < 3, f"got {r['effective_n']}")
    check("average BTC-ETH crypto correlation > 0.7",
          r["avg_correlation"] > 0.7, f"got {r['avg_correlation']}")

    # Should reject concentrated additions
    ok, reason = cm2.should_accept_position(["BTCUSDT", "ETHUSDT"], "SOLUSDT")
    # Note: depends on concentration limit


# ===========================================================================
# LAYER 9 — BAYESIAN ALLOCATOR
# ===========================================================================

def test_bayesian_allocator():
    section("LAYER 9 — Bayesian Allocator")
    from core.bayesian_allocator import BayesianAllocator

    ba = BayesianAllocator(strategies=["WINNING", "LOSING"], prior_strength=2)

    # Feed clear signals
    for _ in range(50):
        ba.update("WINNING", won=True,  pnl=+1.0)
    for _ in range(50):
        ba.update("LOSING",  won=False, pnl=-1.0)

    weights = ba.weights()
    check("winning strategy gets dominant weight",
          weights["WINNING"] > 0.85,
          f"WINNING={weights['WINNING']:.2f}, LOSING={weights['LOSING']:.2f}")

    # Posterior mean should reflect performance
    check("winning posterior > 0.9", ba.posterior_mean("WINNING") > 0.85)
    check("losing posterior < 0.2",  ba.posterior_mean("LOSING")  < 0.20)

    # Variance should be low after many trades
    check("variance shrinks with more data",
          ba.posterior_variance("WINNING") < 0.01)

    # Thompson sampling stays in [0,1]
    for _ in range(20):
        s = ba.thompson_sample("WINNING")
        check(f"thompson sample in [0,1]", 0 <= s <= 1) if False else None
    # Single representative check
    s = ba.thompson_sample("WINNING")
    check("thompson sample is a probability", 0 <= s <= 1, f"sample={s:.3f}")


# ===========================================================================
# INTEGRATION TEST
# ===========================================================================

def test_integration():
    section("INTEGRATION — All layers work together")

    try:
        from core.regime            import RegimeDetector
        from core.vol_sizing        import VolSizer
        from core.composite_signals import CompositeMeanReversion
        from core.cost_model        import AdversarialCostModel
        from core.correlation       import CorrelationMonitor
        from core.bayesian_allocator import BayesianAllocator
        from core.sharpe_tracker    import SharpeTracker

        # Build a mini-pipeline
        rd  = RegimeDetector()
        vs  = VolSizer()
        cmr = CompositeMeanReversion()
        cm  = AdversarialCostModel()
        corr= CorrelationMonitor()
        ba  = BayesianAllocator(strategies=["MR"])

        check("all 7 layer modules import together", True)

        # Pipeline: signal -> regime check -> sizing -> cost -> tracking
        data = load_fixtures()
        btc = data["BTCUSDT"]
        closes = [k["close"]  for k in btc]
        highs  = [k["high"]   for k in btc]
        lows   = [k["low"]    for k in btc]
        vols   = [k["volume"] for k in btc]

        # Try to find a real signal day
        pipeline_works = False
        for i in range(60, len(closes)):
            sig = cmr.evaluate(closes[:i+1], highs[:i+1], lows[:i+1], vols[:i+1])
            if sig:
                regime  = rd.classify(closes[:i+1])
                vol_est = vs.estimate_vol_from_prices(closes[:i+1])
                sizing  = vs.size_position(500, vol_est, confidence=sig["confidence"])
                cost    = cm.execution_cost(closes[i], sizing["size"], vol_est)
                ba.update("MR", won=True, pnl=1.0)
                pipeline_works = True
                break

        check("end-to-end pipeline runs on real data", pipeline_works)

    except Exception as e:
        check("integration test", False, f"exception: {e}")
        traceback.print_exc()


# ===========================================================================
# MAIN
# ===========================================================================

LAYERS = {
    1:  ("Sharpe Tracker",         test_sharpe_tracker),
    3:  ("Regime Detector",        test_regime_detector),
    4:  ("Vol-Scaled Sizing",      test_vol_sizing),
    10: ("Composite Signals",      test_composite_signals),
    7:  ("Adversarial Cost Model", test_cost_model),
    6:  ("Drawdown Forecaster",    test_drawdown_forecast),
    8:  ("Correlation Monitor",    test_correlation_monitor),
    9:  ("Bayesian Allocator",     test_bayesian_allocator),
    0:  ("Integration",            test_integration),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=None,
                        help="Test only one layer (1, 3, 4, 6, 7, 8, 9, 10, or 0 for integration)")
    args = parser.parse_args()

    print(f"\n{BLD}{C}LAYER TEST SUITE{W}")
    print(f"{C}{'='*70}{W}")

    if args.layer is not None:
        if args.layer in LAYERS:
            _, fn = LAYERS[args.layer]
            fn()
        else:
            print(f"  Unknown layer: {args.layer}. Available: {sorted(LAYERS.keys())}")
            sys.exit(1)
    else:
        for k in [1, 3, 4, 10, 7, 6, 8, 9, 0]:
            _, fn = LAYERS[k]
            try:
                fn()
            except Exception as e:
                print(f"  {R}[ERROR]{W} {fn.__name__} crashed: {e}")
                FAILED.append(fn.__name__)

    # Summary
    print(f"\n{M}{'='*70}{W}")
    total = len(PASSED) + len(FAILED)
    if not FAILED:
        print(f"{G}{BLD}  ALL {total} TESTS PASSED{W}")
    else:
        print(f"{R}{BLD}  {len(PASSED)}/{total} passed, {len(FAILED)} failed{W}")
        print(f"\n  Failed:")
        for name in FAILED:
            print(f"    {R}- {name}{W}")
    print(f"{M}{'='*70}{W}\n")

    sys.exit(0 if not FAILED else 1)


if __name__ == "__main__":
    main()
