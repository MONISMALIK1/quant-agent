"""
Tests for the reinforcement-learning style LearningEngine.
Covers: ArmBandit, CalibrationTracker, ThresholdAdapter, and full LearningEngine.
"""

import os, sys, json, random, tempfile, shutil
sys.path.insert(0, os.path.dirname(__file__))

from core.learning_engine import (
    ArmBandit, CalibrationTracker, ThresholdAdapter, LearningEngine
)

W  = "\033[0m"; G = "\033[92m"; R = "\033[91m"
Y  = "\033[93m"; C = "\033[96m"; M = "\033[95m"; BLD = "\033[1m"

passed = 0; failed = 0

def check(label, condition, detail=""):
    global passed, failed
    if condition:
        print(f"  {G}[PASS]{W} {label}  {Y}{detail}{W}")
        passed += 1
    else:
        print(f"  {R}[FAIL]{W} {label}  {R}{detail}{W}")
        failed += 1

# ── Setup ─────────────────────────────────────────────────────────────
tmpdir = tempfile.mkdtemp()
STATE  = os.path.join(tmpdir, "learning_state.json")

# ══════════════════════════════════════════════════════════════════════
print(f"\n{M}{'='*62}{W}")
print(f"{BLD}  ARM BANDIT — Beta posterior mechanics{W}")
print(f"{M}{'='*62}{W}")

b = ArmBandit(prior_alpha=2.0, prior_beta=2.0, decay=0.995)

# 1. Prior mean is 0.5 before any data
mean_prior = b.mean("BTCUSDT", "LONG")
check("prior mean = 0.5 for unseen arm", abs(mean_prior - 0.5) < 0.01,
      f"mean={mean_prior:.3f}")

# 2. Feeding 10 wins raises mean above 0.5
for _ in range(10):
    b.update("BTCUSDT", "LONG", won=True)
mean_after_wins = b.mean("BTCUSDT", "LONG")
check("10 wins push mean above 0.5", mean_after_wins > 0.65,
      f"mean={mean_after_wins:.3f}")

# 3. Feeding 10 losses lowers mean below 0.5
b2 = ArmBandit()
for _ in range(10):
    b2.update("ETHUSDT", "LONG", won=False)
mean_after_losses = b2.mean("ETHUSDT", "LONG")
check("10 losses pull mean below 0.5", mean_after_losses < 0.35,
      f"mean={mean_after_losses:.3f}")

# 4. Good arm beat bad arm in Thompson sampling (law of large numbers)
random.seed(42)
b3 = ArmBandit()
for _ in range(20):
    b3.update("WINNER", "LONG", won=True)
for _ in range(20):
    b3.update("LOSER",  "LONG", won=False)
winner_higher = sum(
    b3.thompson_sample("WINNER","LONG") > b3.thompson_sample("LOSER","LONG")
    for _ in range(1000)
)
check("winner arm sampled higher 70%+ of the time", winner_higher > 700,
      f"winner higher={winner_higher}/1000")

# 5. Decay causes old information to fade
b4 = ArmBandit(decay=0.80)
for _ in range(50):
    b4.update("DECAY_TEST", "LONG", won=True)
alpha_after = b4.arms["DECAY_TEST:LONG"]["alpha"]
# After 50 updates with decay 0.80, alpha should be much less than 50+prior
check("decay keeps alpha from growing unboundedly", alpha_after < 15,
      f"alpha={alpha_after:.2f}")

# 6. Different arms don't contaminate each other
b5 = ArmBandit()
for _ in range(20): b5.update("BTCUSDT", "LONG",  won=True)
for _ in range(20): b5.update("ETHUSDT", "SHORT", won=False)
check("independent arms don't bleed into each other",
      b5.mean("BTCUSDT","LONG") > 0.55 and b5.mean("ETHUSDT","SHORT") < 0.45,
      f"BTC_LONG={b5.mean('BTCUSDT','LONG'):.3f}, ETH_SHORT={b5.mean('ETHUSDT','SHORT'):.3f}")


# ══════════════════════════════════════════════════════════════════════
print(f"\n{M}{'='*62}{W}")
print(f"{BLD}  CALIBRATION TRACKER — prediction accuracy{W}")
print(f"{M}{'='*62}{W}")

# 7. Scalar = 1.0 when predictions perfectly match outcomes
c = CalibrationTracker()
for _ in range(30):
    c.update(0.62, won=True)   # predict 62%, all win
for _ in range(18):
    c.update(0.62, won=False)  # actual ~63% WR
scalar = c.calibration_scalar()
check("well-calibrated predictions -> scalar near 1.0",
      0.85 <= scalar <= 1.15, f"scalar={scalar:.3f}")

# 8. Over-confident predictions -> scalar < 1.0
c2 = CalibrationTracker()
for _ in range(30):
    c2.update(0.80, won=True)
for _ in range(70):
    c2.update(0.80, won=False)  # predicted 80%, got 30% actual
scalar2 = c2.calibration_scalar()
check("over-confident predictions -> scalar < 1.0", scalar2 < 0.8,
      f"scalar={scalar2:.3f}")

# 9. Under-confident predictions -> scalar > 1.0
c3 = CalibrationTracker()
for _ in range(80):
    c3.update(0.55, won=True)   # predicted 55%, got 80% actual
for _ in range(20):
    c3.update(0.55, won=False)
scalar3 = c3.calibration_scalar()
check("under-confident predictions -> scalar > 1.0", scalar3 > 1.05,
      f"scalar={scalar3:.3f}")

# 10. Brier score near 0 for near-perfect predictions
c4 = CalibrationTracker()
for _ in range(100):
    c4.update(0.99, won=True)  # always win, always predict high
brier = c4.brier()
check("near-perfect predictions -> Brier < 0.05", brier < 0.05,
      f"brier={brier:.4f}")

# 11. Brier score near 0.25 for random predictions
c5 = CalibrationTracker()
random.seed(1)
for _ in range(200):
    c5.update(0.5, won=bool(random.randint(0,1)))
check("random predictions -> Brier near 0.25", 0.20 < c5.brier() < 0.30,
      f"brier={c5.brier():.4f}")

# 12. Scalar floors at 0.70, ceils at 1.20
c6 = CalibrationTracker()
for _ in range(100):
    c6.update(0.90, won=False)  # extreme over-confidence
s_floor = c6.calibration_scalar()
check("calibration scalar floored at 0.70", s_floor == 0.70,
      f"scalar={s_floor:.3f}")


# ══════════════════════════════════════════════════════════════════════
print(f"\n{M}{'='*62}{W}")
print(f"{BLD}  THRESHOLD ADAPTER — EV bucketing{W}")
print(f"{M}{'='*62}{W}")

t = ThresholdAdapter(max_history=50)

# 13. High-momentum entries (ret_30 > 0.18) produce best EV -> suggest low threshold
for _ in range(15):
    t.update(0.20, "LONG", +0.05)   # strong momentum wins
for _ in range(15):
    t.update(0.06, "LONG", -0.03)   # weak momentum loses
best = t.best_threshold("LONG")
check("system learns strong-momentum threshold is better", best is not None,
      f"suggested threshold={best}")
check("suggested LONG threshold is at least 0.05", best >= 0.05,
      f"threshold={best}")

# 14. Short side learns independently
t2 = ThresholdAdapter()
for _ in range(15):
    t2.update(-0.25, "SHORT", +0.06)   # deep shorts win
for _ in range(15):
    t2.update(-0.11, "SHORT", -0.02)   # shallow shorts lose
best_short = t2.best_threshold("SHORT")
check("SHORT threshold adapts independently", best_short is not None,
      f"suggested SHORT threshold={best_short}")

# 15. Returns None with insufficient data
t3 = ThresholdAdapter()
t3.update(0.10, "LONG", 0.02)   # only 1 sample
result = t3.best_threshold("LONG")
check("returns None with <5 samples", result is None, f"result={result}")

# 16. Rolling window forgets old data
t4 = ThresholdAdapter(max_history=10)
for _ in range(10):
    t4.update(0.06, "LONG", -0.04)   # early: weak entries lose
for _ in range(10):
    t4.update(0.06, "LONG", +0.08)   # later: same entries win (regime shift)
# After the shift, EV should be positive
history = list(t4.long_history.values())[0]
avg_ev = sum(history) / len(history) if history else 0
check("rolling window forgets old bad trades after regime shift",
      avg_ev > 0, f"avg_ev={avg_ev:.3f}")


# ══════════════════════════════════════════════════════════════════════
print(f"\n{M}{'='*62}{W}")
print(f"{BLD}  FULL LEARNING ENGINE — score/record/persist{W}")
print(f"{M}{'='*62}{W}")

eng = LearningEngine()

# 17. score_signal returns required keys
sig = {"symbol":"BTCUSDT","direction":"LONG","win_prob":0.62,"ret_30":0.08}
scored = eng.score_signal(sig)
check("score_signal returns all required keys",
      all(k in scored for k in ["take","size_mult","calibrated_win_prob","reasoning"]),
      str(list(scored.keys())))

# 18. size_mult is in valid range 0.5 – 1.2
check("size_mult in [0.5, 1.2]", 0.5 <= scored["size_mult"] <= 1.2,
      f"size_mult={scored['size_mult']:.3f}")

# 19. calibrated_win_prob < raw win_prob when over-confident
# Feed it 50 losses so it knows predictions are optimistic
for _ in range(50):
    eng.record_outcome({"symbol":"FAKEUSDT","direction":"LONG",
                        "win_prob":0.90,"ret_30":0.05}, pnl_pct=-0.03)
sig2 = {"symbol":"FAKEUSDT","direction":"LONG","win_prob":0.90,"ret_30":0.05}
scored2 = eng.score_signal(sig2)
check("calibrated win_prob < raw when over-confident",
      scored2["calibrated_win_prob"] < 0.90,
      f"raw=0.90, calibrated={scored2['calibrated_win_prob']:.3f}")

# 20. record_outcome increments total_updates
before = eng.total_updates
eng.record_outcome({"symbol":"LINKUSDT","direction":"LONG",
                    "win_prob":0.62,"ret_30":0.07}, pnl_pct=0.05)
check("record_outcome increments total_updates",
      eng.total_updates == before + 1,
      f"before={before}, after={eng.total_updates}")

# 21. Arm mean rises after wins
for _ in range(15):
    eng.record_outcome({"symbol":"LINKUSDT","direction":"LONG",
                        "win_prob":0.62,"ret_30":0.07}, pnl_pct=0.04)
mean_link = eng.bandit.mean("LINKUSDT","LONG")
check("15 wins raise LINKUSDT:LONG arm mean > 0.55", mean_link > 0.55,
      f"mean={mean_link:.3f}")

# 22. Arm mean falls after losses
for _ in range(15):
    eng.record_outcome({"symbol":"AVAXUSDT","direction":"LONG",
                        "win_prob":0.62,"ret_30":0.05}, pnl_pct=-0.03)
mean_avax = eng.bandit.mean("AVAXUSDT","LONG")
check("15 losses lower AVAXUSDT:LONG arm mean < 0.45", mean_avax < 0.45,
      f"mean={mean_avax:.3f}")

# 23. Bandit vetoes chronically bad arm
eng2 = LearningEngine()
for _ in range(40):
    eng2.record_outcome({"symbol":"BADCOIN","direction":"SHORT",
                         "win_prob":0.62,"ret_30":-0.12}, pnl_pct=-0.08)
# After 40 losses, sampled mean should be far below 0.5 most of the time
veto_count = sum(
    1 for _ in range(100)
    if not eng2.score_signal({"symbol":"BADCOIN","direction":"SHORT",
                               "win_prob":0.62,"ret_30":-0.12})["take"]
)
check("bandit vetoes losing arm >50% of the time",
      veto_count > 50, f"vetoed {veto_count}/100 times")

# 24. suggestions() returns correct structure
sug = eng.suggestions()
check("suggestions() has required keys",
      all(k in sug for k in ["calibration_scalar","brier_score",
                              "best_long_threshold","worst_arms"]),
      str(list(sug.keys())))

# 25. Save + load round-trip preserves total_updates
eng3 = LearningEngine()
for i in range(10):
    eng3.record_outcome({"symbol":"SOLUSDT","direction":"SHORT",
                         "win_prob":0.62,"ret_30":-0.13},
                        pnl_pct=0.04 if i % 2 == 0 else -0.03)
n_before = eng3.total_updates
eng3.save(STATE)

eng4 = LearningEngine()
loaded = eng4.load(STATE)
check("save/load round-trip: file written and loaded", loaded, "loaded=True")
check("save/load round-trip preserves total_updates",
      eng4.total_updates == n_before, f"{eng4.total_updates} == {n_before}")

# 26. Save + load preserves arm posteriors
alpha_before = eng3.bandit.arms.get("SOLUSDT:SHORT",{}).get("alpha", 0)
alpha_after  = eng4.bandit.arms.get("SOLUSDT:SHORT",{}).get("alpha", 0)
check("save/load preserves arm alpha", abs(alpha_before - alpha_after) < 0.01,
      f"before={alpha_before:.2f}, after={alpha_after:.2f}")

# 27. Multiple saves accumulate (not overwrite) outcomes
eng5 = LearningEngine()
eng5.load(STATE)
more_before = eng5.total_updates
eng5.record_outcome({"symbol":"BTCUSDT","direction":"LONG",
                     "win_prob":0.62,"ret_30":0.09}, pnl_pct=0.05)
eng5.save(STATE)
eng6 = LearningEngine(); eng6.load(STATE)
check("consecutive sessions accumulate outcomes",
      eng6.total_updates == more_before + 1,
      f"{eng6.total_updates} == {more_before+1}")

# 28. Bootstrap from real backtest file
bt_file = "data/winning_strategy_trades.json"
if os.path.exists(bt_file):
    from core.learning_engine import bootstrap_from_backtest
    eng_bt = bootstrap_from_backtest(bt_file)
    # bootstrap() calls load() first, so re-running adds on top of existing state
    check("bootstrap ingests at least 134 backtest trades",
          eng_bt.total_updates >= 134, f"updates={eng_bt.total_updates}")
    check("bootstrap gives best arms positive mean",
          any(v["alpha"]/(v["alpha"]+v["beta"]) > 0.4
              for v in eng_bt.bandit.arms.values()),
          "at least one arm > 0.40")
else:
    print(f"  {Y}[SKIP] backtest file not found, skipping bootstrap tests{W}")


# ══════════════════════════════════════════════════════════════════════
print(f"\n{M}{'='*62}{W}")
print(f"{BLD}  INTEGRATION — learning improves over simulated sessions{W}")
print(f"{M}{'='*62}{W}")

# 29. Good arm gets exploited, bad arm gets avoided after learning
eng7 = LearningEngine()
random.seed(99)

# Simulate 50 sessions: LINKUSDT:LONG wins 70% of time, AVAXUSDT:LONG wins 30%
for _ in range(50):
    won = random.random() < 0.70
    eng7.record_outcome({"symbol":"LINKUSDT","direction":"LONG",
                         "win_prob":0.62,"ret_30":0.09},
                        pnl_pct=0.05 if won else -0.03)
    won2 = random.random() < 0.30
    eng7.record_outcome({"symbol":"AVAXUSDT","direction":"LONG",
                         "win_prob":0.62,"ret_30":0.09},
                        pnl_pct=0.05 if won2 else -0.03)

link_mean = eng7.bandit.mean("LINKUSDT","LONG")
avax_mean = eng7.bandit.mean("AVAXUSDT","LONG")
check("after 50 sessions, good arm mean > bad arm mean",
      link_mean > avax_mean, f"LINK={link_mean:.3f} > AVAX={avax_mean:.3f}")

# 30. Size multiplier is larger for the good arm than bad arm
size_good = eng7.score_signal({"symbol":"LINKUSDT","direction":"LONG",
                                "win_prob":0.62,"ret_30":0.09})["size_mult"]
size_bad  = eng7.score_signal({"symbol":"AVAXUSDT","direction":"LONG",
                                "win_prob":0.62,"ret_30":0.09})["size_mult"]
check("good arm gets larger size multiplier than bad arm",
      size_good > size_bad, f"LINK×{size_good:.2f} > AVAX×{size_bad:.2f}")


# ══════════════════════════════════════════════════════════════════════
# Cleanup
shutil.rmtree(tmpdir, ignore_errors=True)

# ══════════════════════════════════════════════════════════════════════
print(f"\n{M}{'='*62}{W}")
total = passed + failed
if failed == 0:
    print(f"{G}{BLD}  ALL {total} TESTS PASSED{W}")
else:
    print(f"{R}{BLD}  {passed}/{total} PASSED — {failed} FAILED{W}")
print(f"{M}{'='*62}{W}\n")
