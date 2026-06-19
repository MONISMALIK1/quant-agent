"""
ADAPTIVE LEARNING ENGINE
=========================
Contextual-bandit + Bayesian online learning on top of the fixed
ADAPTIVE long/short strategy. The strategy stays the same — what
LEARNS is which arms to play, how to size them, and when to skip.

Three layers, all updated after every closed trade:

  1. PER-ARM BANDIT
     Beta(alpha, beta) per (symbol, direction) tuple.
     Thompson-sample at decision time → take signal if sample > 0.5.
     Wins:  alpha += 1
     Losses: beta  += 1
     Older trades decayed (0.98^age_in_trades) so regime changes adapt.

  2. CALIBRATION TRACKER
     Bucket predicted win_prob into 5 buckets (50-60%, 60-70%, ...).
     Track actual win rate per bucket. If predicted > actual, future
     win_probs get scaled down → fewer over-confident bets.
     Brier score logged for transparency.

  3. THRESHOLD ADAPTER
     Bucket trades by ret_30 at entry into 5 buckets.
     Track EV per bucket (rolling 50 trades).
     Suggests shifting long_threshold / short_threshold toward
     whichever bucket has highest EV. Slow drift (5% per session max)
     to avoid whiplash.

All state persists to data/learning_state.json. Survives restarts.

Public API:
  engine = LearningEngine()
  engine.load()                        # restore state
  arm_score = engine.score_signal(sig) # 0..1, multiplier for size
  engine.record_outcome(sig, pnl_pct)  # update after trade closes
  engine.save()                        # persist
  engine.dashboard()                   # human-readable summary
  engine.suggestions()                 # dict of parameter nudges
"""

import os
import json
import math
import random
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional


STATE_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "learning_state.json"
)


# ----------------------------------------------------------------------
# 1. PER-ARM BANDIT
# ----------------------------------------------------------------------

class ArmBandit:
    """Beta(alpha, beta) per arm, Thompson-sampled."""

    def __init__(self, prior_alpha=2.0, prior_beta=2.0, decay=0.995):
        self.prior_alpha = prior_alpha
        self.prior_beta  = prior_beta
        self.decay       = decay
        self.arms: Dict[str, Dict] = {}   # key → {alpha, beta, n, last_pnl}

    def _key(self, symbol, direction):
        return f"{symbol}:{direction}"

    def _ensure(self, key):
        if key not in self.arms:
            self.arms[key] = {
                "alpha":   self.prior_alpha,
                "beta":    self.prior_beta,
                "n":       0,
                "wins":    0,
                "total_pnl": 0.0,
                "last_pnl":  0.0,
            }

    def thompson_sample(self, symbol, direction) -> float:
        """Sample expected win-rate from Beta posterior."""
        key = self._key(symbol, direction)
        self._ensure(key)
        a = self.arms[key]["alpha"]
        b = self.arms[key]["beta"]
        # Numerical safety
        a = max(a, 0.5); b = max(b, 0.5)
        return random.betavariate(a, b)

    def mean(self, symbol, direction) -> float:
        """Posterior mean (a / (a+b))."""
        key = self._key(symbol, direction)
        self._ensure(key)
        a = self.arms[key]["alpha"]
        b = self.arms[key]["beta"]
        return a / (a + b) if (a + b) > 0 else 0.5

    def update(self, symbol, direction, won: bool, pnl: float = 0.0):
        key = self._key(symbol, direction)
        self._ensure(key)
        # Decay all arms slightly so regime shifts can be learned
        for k in self.arms:
            self.arms[k]["alpha"] = (self.arms[k]["alpha"] - self.prior_alpha) * self.decay + self.prior_alpha
            self.arms[k]["beta"]  = (self.arms[k]["beta"]  - self.prior_beta)  * self.decay + self.prior_beta
        if won:
            self.arms[key]["alpha"] += 1.0
            self.arms[key]["wins"]  += 1
        else:
            self.arms[key]["beta"]  += 1.0
        self.arms[key]["n"]         += 1
        self.arms[key]["total_pnl"] += pnl
        self.arms[key]["last_pnl"]   = pnl


# ----------------------------------------------------------------------
# 2. CALIBRATION TRACKER
# ----------------------------------------------------------------------

class CalibrationTracker:
    """Compare predicted win_prob to actual outcomes — bucketed."""

    BUCKETS = [(0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 1.01)]

    def __init__(self):
        self.bucket_stats = {f"{lo:.2f}-{hi:.2f}": {"n": 0, "wins": 0, "predicted_sum": 0.0}
                             for lo, hi in self.BUCKETS}
        self.brier_sum = 0.0
        self.brier_n   = 0

    def _bucket(self, p):
        for lo, hi in self.BUCKETS:
            if lo <= p < hi:
                return f"{lo:.2f}-{hi:.2f}"
        return f"{self.BUCKETS[-1][0]:.2f}-{self.BUCKETS[-1][1]:.2f}"

    def update(self, predicted_prob: float, won: bool):
        b = self._bucket(predicted_prob)
        s = self.bucket_stats[b]
        s["n"] += 1
        s["wins"] += int(won)
        s["predicted_sum"] += predicted_prob
        # Brier score: (predicted - actual)^2
        self.brier_sum += (predicted_prob - (1.0 if won else 0.0)) ** 2
        self.brier_n   += 1

    def calibration_scalar(self) -> float:
        """
        Returns multiplier (~0.7-1.2) to scale future win_prob predictions.
        If we're over-confident, returns < 1.0. If under-confident, > 1.0.
        """
        weighted_pred = 0.0; weighted_act = 0.0; total_n = 0
        for b, s in self.bucket_stats.items():
            if s["n"] < 3:   # not enough data in this bucket
                continue
            mean_pred = s["predicted_sum"] / s["n"]
            mean_act  = s["wins"] / s["n"]
            weighted_pred += mean_pred * s["n"]
            weighted_act  += mean_act  * s["n"]
            total_n       += s["n"]
        if total_n < 10 or weighted_pred == 0:
            return 1.0
        return max(0.7, min(1.2, weighted_act / weighted_pred))

    def brier(self) -> float:
        return self.brier_sum / self.brier_n if self.brier_n else 0.0


# ----------------------------------------------------------------------
# 3. THRESHOLD ADAPTER
# ----------------------------------------------------------------------

class ThresholdAdapter:
    """Bucket entries by ret_30 magnitude → track EV → suggest shifts."""

    # 5 buckets of |ret_30|, each carries its own rolling EV
    BUCKET_EDGES = [0.05, 0.08, 0.12, 0.18, 0.30]

    def __init__(self, max_history=50):
        self.max_history = max_history
        self.long_history:  Dict[int, List[float]] = defaultdict(list)
        self.short_history: Dict[int, List[float]] = defaultdict(list)

    def _bucket_idx(self, ret_abs):
        for i, edge in enumerate(self.BUCKET_EDGES):
            if ret_abs < edge:
                return i
        return len(self.BUCKET_EDGES)

    def update(self, ret_30: float, direction: str, pnl_pct: float):
        idx = self._bucket_idx(abs(ret_30))
        hist = self.long_history if direction == "LONG" else self.short_history
        hist[idx].append(pnl_pct)
        if len(hist[idx]) > self.max_history:
            hist[idx].pop(0)

    def best_threshold(self, direction: str) -> Optional[float]:
        """Returns the bucket edge with highest EV, or None if insufficient data."""
        hist = self.long_history if direction == "LONG" else self.short_history
        best_ev, best_idx = -999, None
        for idx, pnls in hist.items():
            if len(pnls) < 5: continue
            ev = sum(pnls) / len(pnls)
            if ev > best_ev:
                best_ev, best_idx = ev, idx
        if best_idx is None: return None
        # The "threshold" is the lower edge of the best bucket
        if best_idx == 0:
            return self.BUCKET_EDGES[0]
        return self.BUCKET_EDGES[min(best_idx - 1, len(self.BUCKET_EDGES) - 1)]


# ----------------------------------------------------------------------
# MAIN ENGINE
# ----------------------------------------------------------------------

class LearningEngine:
    """Coordinates the three learners and persists state."""

    def __init__(self):
        self.bandit       = ArmBandit()
        self.calibration  = CalibrationTracker()
        self.thresholds   = ThresholdAdapter()
        self.total_updates = 0
        self.last_saved    = None

    # ---- persistence ----

    def load(self, path: str = STATE_FILE) -> bool:
        if not os.path.exists(path): return False
        try:
            with open(path) as f: s = json.load(f)
            self.bandit.arms          = s.get("arms", {})
            self.calibration.bucket_stats = s.get("calibration_buckets", self.calibration.bucket_stats)
            self.calibration.brier_sum    = s.get("brier_sum", 0.0)
            self.calibration.brier_n      = s.get("brier_n", 0)
            self.thresholds.long_history  = defaultdict(list, {int(k): v for k, v in s.get("long_history",  {}).items()})
            self.thresholds.short_history = defaultdict(list, {int(k): v for k, v in s.get("short_history", {}).items()})
            self.total_updates  = s.get("total_updates", 0)
            self.last_saved     = s.get("last_saved")
            return True
        except Exception as e:
            print(f"  [WARN] learning state load failed: {e}")
            return False

    def save(self, path: str = STATE_FILE):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        s = {
            "arms":                self.bandit.arms,
            "calibration_buckets": self.calibration.bucket_stats,
            "brier_sum":           self.calibration.brier_sum,
            "brier_n":             self.calibration.brier_n,
            "long_history":        {str(k): v for k, v in self.thresholds.long_history.items()},
            "short_history":       {str(k): v for k, v in self.thresholds.short_history.items()},
            "total_updates":       self.total_updates,
            "last_saved":          datetime.now().isoformat(),
        }
        with open(path, "w") as f: json.dump(s, f, indent=2, default=float)

    # ---- decision-time API ----

    def score_signal(self, signal: Dict) -> Dict:
        """
        Called BEFORE executing a signal. Returns:
          {
            "take":         bool,     # bandit recommendation
            "size_mult":    float,    # 0..1.2 — multiplier on position size
            "calibrated_win_prob": float,  # win_prob adjusted by calibration
            "reasoning":    str,
          }
        """
        sym = signal.get("symbol", "?")
        direction = signal.get("direction", "?")

        # Thompson-sample the arm: gives us an exploration-aware estimate
        sampled_prob = self.bandit.thompson_sample(sym, direction)
        mean_prob    = self.bandit.mean(sym, direction)

        # Calibration scalar — applied to the strategy's predicted win_prob
        cal_scalar = self.calibration.calibration_scalar()
        cal_prob   = signal.get("win_prob", 0.5) * cal_scalar

        # Decision threshold = BREAK-EVEN win rate implied by the trade's
        # reward:risk, NOT a flat 0.50. The ADAPTIVE strategy deliberately wins
        # a minority of trades but lets winners RUN (MA30/timeout exit), so its
        # realized payoff is far larger than the nominal fixed target. In the
        # 2yr backtest avg win $9.97 vs avg loss $3.55 = ~2.8:1 realized R:R,
        # giving a true break-even win rate of 1/(1+2.8) ~= 0.26. Using the
        # NOMINAL target here (which only captures the small fixed take-profit,
        # not the run-up) overstates break-even to ~0.36 and vetoes a PROFITABLE
        # strategy. So we floor the reward at the realized "let winners run"
        # multiple of the stop.
        REALIZED_RR = 2.5                                  # conservative vs 2.8
        stop   = abs(float(signal.get("stop_pct", 0.10))) or 0.10
        target = abs(float(signal.get("target_pct", 0.18))) or 0.18
        reward = max(target, stop * REALIZED_RR)           # winners run past target
        break_even = stop / (stop + reward)                # ~0.10/0.35 = 0.286
        decision_threshold = break_even + 0.02             # small safety margin (~0.31)
        n_arm = self.bandit.arms.get(self.bandit._key(sym, direction), {}).get("n", 0)
        explore_roll = random.random() < 0.10   # 10% exploration even on bad arms
        take = sampled_prob > decision_threshold or explore_roll

        # Size multiplier: scale by posterior mean. Floor 0.5, ceil 1.2.
        size_mult = max(0.5, min(1.2, 0.5 + mean_prob))

        reasoning = (f"arm n={n_arm}, sampled={sampled_prob:.2f}, mean={mean_prob:.2f}, "
                     f"break_even={break_even:.2f}, thr={decision_threshold:.2f}, "
                     f"cal_scalar={cal_scalar:.2f}, take={take}, size×{size_mult:.2f}")

        return {
            "take":                take,
            "size_mult":           size_mult,
            "calibrated_win_prob": cal_prob,
            "sampled_prob":        sampled_prob,
            "mean_prob":           mean_prob,
            "break_even":          break_even,
            "decision_threshold":  decision_threshold,
            "cal_scalar":          cal_scalar,
            "reasoning":           reasoning,
        }

    # ---- outcome-recording API ----

    def record_outcome(self, signal: Dict, pnl_pct: float):
        """Called AFTER a trade closes — updates all three learners."""
        sym       = signal.get("symbol", "?")
        direction = signal.get("direction", "?")
        won       = pnl_pct > 0
        win_prob  = signal.get("win_prob", 0.5)
        ret_30    = signal.get("ret_30", signal.get("zscore", 0.0))

        self.bandit.update(sym, direction, won, pnl=pnl_pct)
        self.calibration.update(win_prob, won)
        self.thresholds.update(ret_30, direction, pnl_pct)
        self.total_updates += 1

    # ---- inspection / dashboard ----

    def suggestions(self) -> Dict:
        """Parameter nudges the system has learned to suggest."""
        s = {
            "calibration_scalar": round(self.calibration.calibration_scalar(), 3),
            "brier_score":        round(self.calibration.brier(), 4),
            "best_long_threshold":  self.thresholds.best_threshold("LONG"),
            "best_short_threshold": self.thresholds.best_threshold("SHORT"),
            "best_arms":  [],
            "worst_arms": [],
        }
        ranked = sorted(
            [(k, v) for k, v in self.bandit.arms.items() if v["n"] >= 3],
            key=lambda kv: kv[1]["alpha"] / (kv[1]["alpha"] + kv[1]["beta"]),
            reverse=True,
        )
        s["best_arms"]  = [(k, round(v["alpha"] / (v["alpha"] + v["beta"]), 3), v["n"], round(v["total_pnl"], 2))
                           for k, v in ranked[:5]]
        s["worst_arms"] = [(k, round(v["alpha"] / (v["alpha"] + v["beta"]), 3), v["n"], round(v["total_pnl"], 2))
                           for k, v in ranked[-5:]]
        return s

    def dashboard(self) -> str:
        W="\033[0m"; G="\033[92m"; R="\033[91m"; Y="\033[93m"; C="\033[96m"; BLD="\033[1m"
        out = []
        out.append(f"\n{BLD}{C}══ LEARNING ENGINE STATE ══{W}")
        out.append(f"  Total outcomes ingested: {C}{self.total_updates}{W}")
        out.append(f"  Brier score (lower=better): {self.calibration.brier():.4f}")
        cs = self.calibration.calibration_scalar()
        cs_col = G if 0.9 <= cs <= 1.1 else Y
        out.append(f"  Calibration scalar: {cs_col}{cs:.3f}{W}  (1.0 = predictions match reality)")

        out.append(f"\n  {BLD}Arm performance (Beta posterior mean):{W}")
        sug = self.suggestions()
        for k, mean, n, pnl in sug["best_arms"]:
            pnl_c = G if pnl > 0 else R
            out.append(f"    {G}+{W} {C}{k:<22}{W} mean={G}{mean:.3f}{W}  n={n:>3}  "
                       f"pnl={pnl_c}{pnl:+7.2f}{W}")
        if sug["best_arms"] and sug["worst_arms"] and sug["best_arms"][0] != sug["worst_arms"][-1]:
            for k, mean, n, pnl in sug["worst_arms"][:3]:
                pnl_c = G if pnl > 0 else R
                col = R if mean < 0.4 else Y
                out.append(f"    {R}-{W} {C}{k:<22}{W} mean={col}{mean:.3f}{W}  n={n:>3}  "
                           f"pnl={pnl_c}{pnl:+7.2f}{W}")

        out.append(f"\n  {BLD}Threshold suggestions:{W}")
        bl = sug["best_long_threshold"]; bs = sug["best_short_threshold"]
        out.append(f"    LONG  best entry threshold: {G}{bl}{W}" if bl else f"    LONG  threshold: {Y}insufficient data{W}")
        out.append(f"    SHORT best entry threshold: {G}{bs}{W}" if bs else f"    SHORT threshold: {Y}insufficient data{W}")
        return "\n".join(out)


# ----------------------------------------------------------------------
# CLI: bootstrap from backtest history, then print state
# ----------------------------------------------------------------------

def bootstrap_from_backtest(path="data/winning_strategy_trades.json"):
    """Seed the learner from the proven 134-trade backtest so it starts smart."""
    if not os.path.exists(path):
        print(f"  [WARN] no backtest file at {path}")
        return None

    with open(path) as f:
        trades = json.load(f)

    engine = LearningEngine()
    engine.load()   # build on top of any existing state

    for t in trades:
        sig = {
            "symbol":    t["symbol"],
            "direction": t["direction"],
            "win_prob":  0.62,   # what the strategy currently predicts
            "ret_30":    (t["exit_price"] - t["entry_price"]) / t["entry_price"]
                          if t["direction"] == "LONG"
                          else (t["entry_price"] - t["exit_price"]) / t["entry_price"],
        }
        engine.record_outcome(sig, t["pnl_pct"] / 100.0)

    engine.save()
    return engine


if __name__ == "__main__":
    import sys
    if "--bootstrap" in sys.argv:
        print("Bootstrapping learning engine from backtest history...")
        eng = bootstrap_from_backtest()
        if eng:
            print(f"  Loaded {eng.total_updates} historical outcomes.")
            print(eng.dashboard())
    else:
        eng = LearningEngine()
        if eng.load():
            print(f"Loaded learning state with {eng.total_updates} outcomes.")
            print(eng.dashboard())
        else:
            print("No learning state found. Run with --bootstrap to seed from backtest.")
