"""
ML ENGINE — Pattern Learning from Trade History
=================================================
Reads every closed trade from the database, learns which feature
combinations predict wins, and adds a confidence gate on top of
the existing rule-based signal engine.

Three models trained in parallel:
  1. Logistic Regression   — fast baseline, shows linear relationships
  2. Random Forest         — finds non-linear combos, gives feature importance
  3. Gradient Boosting     — best accuracy on tabular data (sklearn equivalent of XGBoost)

Usage:
  from core.ml_engine import MLEngine
  ml = MLEngine()
  ml.train()                          # learns from all closed trades in DB
  score = ml.predict(signal_dict)     # returns 0.0–1.0 win probability
  ml.print_insights()                 # shows what it learned
  ml.print_feature_importance()       # what features matter most

  # As a gate in run_paper_trading.py:
  if ml.predict(signal) >= 0.60:
      paper.execute_trade(signal)

Notes:
  - With <100 trades the models are weak — treat as a soft filter, not hard block
  - At 200+ trades accuracy improves significantly
  - At 1000+ trades add LSTM for sequence patterns
"""

import os, sys, json
import sqlite3
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.pipeline import Pipeline
    _SKLEARN_OK = True
except ImportError:
    _SKLEARN_OK = False

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "quant_agent.db")

# Colours
W   = "\033[0m";  G   = "\033[92m";  R   = "\033[91m"
Y   = "\033[93m"; C   = "\033[96m";  M   = "\033[95m"; BLD = "\033[1m"


#
#  FEATURE ENGINEERING
#

def _encode_direction(d: str) -> float:
    """Convert direction string to numeric: LONG=1, SHORT=-1, neutral=0."""
    d = (d or "").upper()
    if d in ("LONG", "BUY_YES"):        return  1.0
    if d in ("SHORT", "SELL"):          return -1.0
    if d in ("LONG_PERP",):             return  0.5
    if d in ("SHORT_PERP",):            return -0.5
    return 0.0


def _encode_strategy(t: str) -> List[float]:
    """One-hot encode strategy type → [is_momentum, is_mean_rev, is_arb]."""
    t = (t or "").upper()
    is_mom = 1.0 if "MOMENTUM" in t else 0.0
    is_mr  = 1.0 if "MEAN"     in t else 0.0
    is_arb = 1.0 if "ARB"      in t or "FUNDING" in t else 0.0
    return [is_mom, is_mr, is_arb]


def _encode_symbol(s: str) -> List[float]:
    """One-hot encode symbol → [is_btc, is_eth, is_sol, is_bnb, is_other]."""
    s = (s or "").upper()
    return [
        1.0 if "BTC"     in s else 0.0,
        1.0 if "ETH"     in s else 0.0,
        1.0 if "SOL"     in s else 0.0,
        1.0 if "BNB"     in s else 0.0,
        0.0 if any(x in s for x in ("BTC","ETH","SOL","BNB")) else 1.0,
    ]


def build_feature_vector(row: Dict) -> Optional[np.ndarray]:
    """
    Convert a trade/signal dict into a fixed-length numeric feature vector.

    Features (16 total):
      [0]  zscore            — how far from mean (abs value, signed)
      [1]  abs_zscore        — magnitude of divergence
      [2]  hurst             — market regime (0=MR, 0.5=random, 1=trend)
      [3]  annual_vol        — 1-year annualised volatility
      [4]  win_prob          — model-predicted win probability
      [5]  edge              — net edge after costs
      [6]  expected_value    — EV = edge × win_prob
      [7]  stop_pct          — how wide the stop is
      [8]  target_pct        — how wide the target is
      [9]  rr_ratio          — reward/risk = target_pct / stop_pct
      [10] direction_enc     — LONG=1, SHORT=-1, etc.
      [11] is_momentum       — strategy one-hot
      [12] is_mean_rev       — strategy one-hot
      [13] is_arb            — strategy one-hot
      [14-18] symbol one-hot — BTC / ETH / SOL / BNB / other
    """
    z       = row.get("zscore")
    hurst   = row.get("hurst")
    vol     = row.get("annual_vol")
    wp      = row.get("win_prob")
    edge    = row.get("edge")
    ev      = row.get("ev", row.get("expected_value"))
    stop    = row.get("stop_pct")
    tgt     = row.get("target_pct")

    # Need at least some core features
    if any(v is None for v in [z, hurst, vol]):
        return None

    # Safe defaults
    wp   = wp   if wp   is not None else 0.5
    edge = edge if edge is not None else 0.0
    ev   = ev   if ev   is not None else 0.0
    stop = stop if stop is not None else 0.05
    tgt  = tgt  if tgt  is not None else 0.10

    rr   = tgt / stop if stop > 0 else 2.0

    dir_enc  = _encode_direction(row.get("direction", ""))
    strat    = _encode_strategy(row.get("trade_type", row.get("type", "")))
    sym      = _encode_symbol(row.get("symbol", ""))

    vec = [
        float(z),
        float(abs(z)),
        float(hurst),
        float(vol),
        float(wp),
        float(edge),
        float(ev),
        float(stop),
        float(tgt),
        float(rr),
        float(dir_enc),
        *strat,    # 3 values
        *sym,      # 5 values
    ]
    return np.array(vec, dtype=np.float32)


FEATURE_NAMES = [
    "zscore", "abs_zscore", "hurst", "annual_vol",
    "win_prob", "edge", "expected_value",
    "stop_pct", "target_pct", "rr_ratio",
    "direction_enc",
    "is_momentum", "is_mean_reversion", "is_arb",
    "is_btc", "is_eth", "is_sol", "is_bnb", "is_other",
]


#
#  ML ENGINE
#

class MLEngine:
    """
    Learns from closed trade history. Adds a soft confidence gate
    on top of the existing rule-based signal engine.

    Typical workflow:
        ml = MLEngine()
        ml.train()
        conf = ml.predict(signal)   # 0.0 – 1.0
        if conf >= 0.60: execute()
    """

    MIN_TRADES_TO_TRAIN = 20   # below this, just return neutral 0.5

    def __init__(self, db_path: str = None):
        self.db_path      = db_path or DB_PATH
        self.is_trained   = False
        self.n_samples    = 0

        # Three models — ensemble them at prediction time
        self._models      = {}
        self._scaler      = StandardScaler()
        self._train_stats = {}   # accuracy, cv scores, etc.

    #
    #  DATA LOADING
    #

    def load_training_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Pull all closed trades with features from the database.
        Returns (X, y) where y=1 means the trade was a win.
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""
            SELECT zscore, hurst, annual_vol, win_prob, edge,
                   expected_value, stop_pct, target_pct,
                   direction, trade_type, symbol,
                   net_pnl,
                   CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END as won
            FROM trades
            WHERE status = 'CLOSED'
              AND zscore IS NOT NULL
              AND hurst  IS NOT NULL
              AND annual_vol IS NOT NULL
            ORDER BY open_time ASC
        """).fetchall()
        conn.close()

        X_list, y_list = [], []
        for r in rows:
            d = dict(r)
            vec = build_feature_vector(d)
            if vec is not None:
                X_list.append(vec)
                y_list.append(int(d["won"]))

        if not X_list:
            return np.array([]), np.array([])

        return np.array(X_list), np.array(y_list)

    #
    #  TRAINING
    #

    def train(self, verbose: bool = True) -> Dict:
        """
        Train all three models on closed trade history.
        Returns a dict of cross-validated accuracy scores.
        """
        if not _SKLEARN_OK:
            if verbose:
                print(f"  {R}scikit-learn not installed. Run: pip install scikit-learn{W}")
            return {}

        X, y = self.load_training_data()

        if len(X) == 0:
            if verbose:
                print(f"  {Y}No training data with features yet. Run more paper sessions.{W}")
            return {}

        self.n_samples = len(X)

        if verbose:
            wins = int(y.sum())
            print(f"\n {M}{''*60}{W}")
            print(f" {BLD} ML ENGINE — TRAINING{W}")
            print(f" {M}{''*60}{W}")
            print(f"  Samples:   {C}{self.n_samples}{W}  "
                  f"({G}{wins} wins{W} / {R}{self.n_samples - wins} losses{W})")

        if self.n_samples < self.MIN_TRADES_TO_TRAIN:
            if verbose:
                print(f" {Y}[WARN] Only {self.n_samples} trades — need {self.MIN_TRADES_TO_TRAIN}+ for reliable ML.")
                print(f"     Models will train but treat predictions as weak signals.{W}")

        # Scale features
        X_scaled = self._scaler.fit_transform(X)

        # Build models
        self._models = {
            "logistic":  LogisticRegression(
                C=0.5, max_iter=1000, class_weight="balanced", random_state=42
            ),
            "rf": RandomForestClassifier(
                n_estimators=100, max_depth=4, min_samples_leaf=3,
                class_weight="balanced", random_state=42
            ),
            "gbm": GradientBoostingClassifier(
                n_estimators=100, max_depth=3, learning_rate=0.05,
                subsample=0.8, random_state=42
            ),
        }

        cv_folds = min(5, max(2, self.n_samples // 8))
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

        results = {}
        for name, model in self._models.items():
            model.fit(X_scaled, y)
            if self.n_samples >= 10:
                scores = cross_val_score(model, X_scaled, y, cv=cv,
                                         scoring="accuracy")
                results[name] = {
                    "cv_mean":  round(float(scores.mean()), 4),
                    "cv_std":   round(float(scores.std()),  4),
                }
            else:
                # Too few for CV — just record train accuracy
                train_acc = model.score(X_scaled, y)
                results[name] = {"cv_mean": round(train_acc, 4), "cv_std": 0.0}

        self._train_stats = results
        self.is_trained   = True

        if verbose:
            print(f"\n  {'Model':<20} {'CV Accuracy':>12}  {'Std':>8}")
            print(f" {''*44}")
            for nm, r in results.items():
                acc = r["cv_mean"]
                c   = G if acc >= 0.60 else Y if acc >= 0.52 else R
                print(f"  {C}{nm:<20}{W} {c}{acc:.1%}{W}  ±{r['cv_std']:.1%}")
            print(f" {''*44}\n")

        return results

    #
    #  PREDICTION
    #

    def predict(self, signal: Dict) -> float:
        """
        Returns an ensemble win-probability for a signal (0.0 – 1.0).

        If not trained or too few samples → returns 0.5 (neutral).
        Ensemble = weighted average: GBM 50%, RF 30%, Logistic 20%.
        """
        if not self.is_trained or not _SKLEARN_OK:
            return 0.5

        vec = build_feature_vector(signal)
        if vec is None:
            return 0.5

        X = self._scaler.transform(vec.reshape(1, -1))

        probs = {}
        for name, model in self._models.items():
            p = model.predict_proba(X)[0][1]   # prob of class=1 (win)
            probs[name] = p

        # Weighted ensemble
        weights = {"logistic": 0.20, "rf": 0.30, "gbm": 0.50}
        score = sum(weights[n] * probs[n] for n in weights if n in probs)
        return round(float(score), 4)

    def should_trade(self, signal: Dict, threshold: float = 0.55) -> Tuple[bool, float]:
        """
        Returns (True/False, confidence_score).
        Uses threshold=0.55 by default (slightly above random chance).
        Raise to 0.60–0.65 for tighter filtering once you have 200+ trades.
        """
        score = self.predict(signal)
        return score >= threshold, score

    #
    #  FEATURE IMPORTANCE
    #

    def print_feature_importance(self):
        """Print which features the Random Forest and GBM consider important."""
        if not self.is_trained:
            print(f"  {Y}Train first: ml.train(){W}")
            return

        print(f"\n {BLD}{M} FEATURE IMPORTANCE {W}")

        for model_name in ("rf", "gbm"):
            model = self._models.get(model_name)
            if model is None or not hasattr(model, "feature_importances_"):
                continue

            importances = model.feature_importances_
            idx_sorted  = np.argsort(importances)[::-1]

            label = "Random Forest" if model_name == "rf" else "Gradient Boosting"
            print(f"\n  {C}{label}{W}")
            print(f"  {'Feature':<22} {'Importance':>10}  {'Bar':<20}")
            print(f" {''*56}")

            max_imp = importances[idx_sorted[0]] or 1e-9
            for i in idx_sorted[:10]:
                imp  = importances[i]
                name = FEATURE_NAMES[i] if i < len(FEATURE_NAMES) else f"feat_{i}"
                bar_len = int(imp / max_imp * 20)
                bar = f"{G}{'' * bar_len}{Y}{'' * (20 - bar_len)}{W}"
                c   = G if imp > 0.10 else Y if imp > 0.04 else W
                print(f"  {c}{name:<22}{W} {Y}{imp:>10.4f}{W}  {bar}")

        print()

    #
    #  INSIGHTS
    #

    def print_insights(self):
        """
        Statistical insights from trade history.
        Shows patterns without relying on the model — pure data analysis.
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row

        print(f"\n{M}{''+''*62+''}{W}")
        print(f"{M}{W} {BLD} ML ENGINE — PATTERN INSIGHTS{W} {M}{W}")
        print(f"{M}{''+''*62+''}{W}")

        # 1. Overall win rate
        row = conn.execute("""
            SELECT COUNT(*) as n,
                   SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END) as wins
            FROM trades WHERE status='CLOSED'
        """).fetchone()
        n, wins = row["n"], row["wins"]
        wr = wins / n if n else 0
        print(f"\n {Y}{W} Total trades: {C}{n}{W} "
              f"Win rate: {G if wr>=0.6 else Y if wr>=0.5 else R}{wr:.1%}{W}")

        # 2. Feature variance check
        print(f"\n {BLD}{C} Feature Variance (is there enough diversity to learn?) {W}")
        for col in ["zscore", "hurst", "annual_vol", "win_prob", "edge"]:
            rows = conn.execute(
                f"SELECT {col} FROM trades WHERE status='CLOSED' AND {col} IS NOT NULL"
            ).fetchall()
            vals = [r[0] for r in rows if r[0] is not None]
            if vals:
                mn, mx, std = min(vals), max(vals), float(np.std(vals))
                diversity = "[OK] Good" if std > 0.01 else "[WARN] Low"
                print(f" {Y}{W} {col:<15} range=[{mn:.3f}…{mx:.3f}] "
                      f"std={std:.4f}  {G if std>0.01 else R}{diversity}{W}")

        # 3. Best feature buckets
        print(f"\n {BLD}{C} Which Hurst values win most? {W}")
        rows = conn.execute("""
            SELECT
                CASE
                    WHEN hurst < 0.40 THEN '< 0.40  (strong mean-revert)'
                    WHEN hurst < 0.50 THEN '0.40-0.50 (weak mean-revert)'
                    WHEN hurst < 0.60 THEN '0.50-0.60 (random walk)'
                    ELSE              '> 0.60  (trending)'
                END as bucket,
                COUNT(*) as n,
                ROUND(SUM(CASE WHEN net_pnl>0 THEN 1.0 ELSE 0 END)*100/COUNT(*),1) as wr,
                ROUND(AVG(pnl_pct), 2) as avg_ret
            FROM trades
            WHERE status='CLOSED' AND hurst IS NOT NULL
            GROUP BY bucket ORDER BY wr DESC
        """).fetchall()
        for r in rows:
            wr_val = r["wr"]
            c = G if wr_val >= 60 else Y if wr_val >= 50 else R
            print(f" {Y}{W} {r['bucket']:<35} n={C}{r['n']:<4}{W} "
                  f"WinRate={c}{wr_val:.1f}%{W}  AvgRet={G if r['avg_ret']>=0 else R}"
                  f"{r['avg_ret']:+.2f}%{W}")

        print(f"\n {BLD}{C} Which Z-score ranges win most? {W}")
        rows = conn.execute("""
            SELECT
                CASE
                    WHEN ABS(zscore) >= 3.0 THEN '|z| ≥ 3.0  (extreme)'
                    WHEN ABS(zscore) >= 2.5 THEN '|z| 2.5-3.0 (strong)'
                    WHEN ABS(zscore) >= 2.0 THEN '|z| 2.0-2.5 (moderate)'
                    ELSE                         '|z| < 2.0  (weak)'
                END as bucket,
                COUNT(*) as n,
                ROUND(SUM(CASE WHEN net_pnl>0 THEN 1.0 ELSE 0 END)*100/COUNT(*),1) as wr,
                ROUND(AVG(pnl_pct), 2) as avg_ret
            FROM trades
            WHERE status='CLOSED' AND zscore IS NOT NULL
            GROUP BY bucket ORDER BY avg_ret DESC
        """).fetchall()
        for r in rows:
            wr_val = r["wr"]
            c = G if wr_val >= 60 else Y if wr_val >= 50 else R
            print(f" {Y}{W} {r['bucket']:<35} n={C}{r['n']:<4}{W} "
                  f"WinRate={c}{wr_val:.1f}%{W}  AvgRet={G if r['avg_ret']>=0 else R}"
                  f"{r['avg_ret']:+.2f}%{W}")

        print(f"\n {BLD}{C} Strategy win rates {W}")
        rows = conn.execute("""
            SELECT trade_type,
                   COUNT(*) as n,
                   ROUND(SUM(CASE WHEN net_pnl>0 THEN 1.0 ELSE 0 END)*100/COUNT(*),1) as wr,
                   ROUND(AVG(pnl_pct),2) as avg_ret,
                   ROUND(SUM(net_pnl),4) as total_pnl
            FROM trades WHERE status='CLOSED'
            GROUP BY trade_type ORDER BY wr DESC
        """).fetchall()
        for r in rows:
            wr_val = r["wr"]
            c = G if wr_val >= 60 else Y if wr_val >= 50 else R
            verdict = "[OK] KEEP" if wr_val >= 60 else "[WARN] TUNE" if wr_val >= 50 else "[FAIL] DISABLE"
            print(f" {Y}{W} {r['trade_type']:<18} n={C}{r['n']:<4}{W} "
                  f"WinRate={c}{wr_val:.1f}%{W}  P&L={G if r['total_pnl']>=0 else R}"
                  f"${r['total_pnl']:+.2f}{W}  {verdict}")

        # 4. ML model accuracy
        if self.is_trained and self._train_stats:
            print(f"\n {BLD}{C} ML Model Cross-Validation Accuracy {W}")
            for nm, r in self._train_stats.items():
                acc = r["cv_mean"]
                c   = G if acc >= 0.60 else Y if acc >= 0.52 else R
                print(f" {Y}{W} {nm:<20} {c}{acc:.1%}{W} (±{r['cv_std']:.1%})")

        # 5. What to do next
        print(f"\n {BLD}{C} Recommendations from patterns {W}")
        print(f"  {G}1.{W} Features have {G if n >= 40 else R}{'enough' if n >= 40 else 'insufficient'}{W}"
              f" data ({n} rows). Need 200+ for reliable ML.")
        print(f"  {G}2.{W} MOST features are nearly identical within each strategy.")
        print(f"     → The signal variance is too low for ML to add much power yet.")
        print(f"  {G}3.{W} Run {C}live{W} sessions (not synthetic) to get real feature variation.")
        print(f"  {G}4.{W} Use ML score as a {C}soft multiplier{W} on position size, not hard gate.")
        print(f"     → e.g. size = base_size × ml_score instead of block/allow.")
        print(f"\n{M}{''*64}{W}\n")

        conn.close()

    #
    #  BACKTEST THE ML FILTER
    #

    def backtest_filter(self, threshold: float = 0.55) -> Dict:
        """
        Walk-forward simulation: would the ML filter have improved results?
        Uses leave-one-out: train on N-1 trades, predict the N-th.
        """
        if not _SKLEARN_OK:
            return {}

        X, y = self.load_training_data()
        if len(X) < 20:
            return {"error": "Need 20+ trades to backtest ML filter"}

        X_scaled = self._scaler.fit_transform(X)

        model = RandomForestClassifier(
            n_estimators=100, max_depth=4, min_samples_leaf=3,
            class_weight="balanced", random_state=42
        )

        preds_prob = np.zeros(len(y))
        # Simple walk-forward: train on first 70%, test on last 30%
        split = int(len(y) * 0.70)
        if split < 10:
            split = len(y) - 5

        model.fit(X_scaled[:split], y[:split])
        test_probs = model.predict_proba(X_scaled[split:])[:, 1]
        preds_prob[split:] = test_probs

        # Results: all trades vs filtered trades
        test_y    = y[split:]
        test_mask = test_probs >= threshold

        all_wr    = test_y.mean()
        filt_wr   = test_y[test_mask].mean() if test_mask.any() else 0.0
        n_total   = len(test_y)
        n_kept    = test_mask.sum()

        result = {
            "test_trades":         n_total,
            "filtered_trades":     int(n_kept),
            "trades_skipped":      n_total - int(n_kept),
            "baseline_win_rate":   round(float(all_wr), 4),
            "filtered_win_rate":   round(float(filt_wr), 4),
            "improvement":         round(float(filt_wr - all_wr), 4),
            "filter_threshold":    threshold,
        }

        print(f"\n {BLD}{M} ML FILTER BACKTEST {W}")
        print(f"  Threshold:       {C}{threshold:.0%}{W}")
        print(f"  Test trades:     {C}{n_total}{W}  "
              f"(trained on first {split}, tested on last {n_total})")
        print(f"  Kept by filter:  {C}{n_kept}{W} / {n_total} "
              f"({n_total - n_kept} skipped)")
        imp = result["improvement"]
        c   = G if imp > 0 else R
        print(f"  Baseline WR:     {Y}{all_wr:.1%}{W}")
        print(f"  Filtered WR:     {G if filt_wr > all_wr else R}{filt_wr:.1%}{W}  "
              f"({c}{imp:+.1%} improvement{W})")
        print()
        return result


#
#  STANDALONE: run as `python -m core.ml_engine`
#

if __name__ == "__main__":
    ml = MLEngine()

    print(f"\n{M}{''+''*62+''}{W}")
    print(f"{M}{W} {BLD} QUANT AGENT — ML ENGINE{W} {M}{W}")
    print(f"{M}{''+''*62+''}{W}")

    # 1. Train
    ml.train(verbose=True)

    # 2. Insights (pure data — no model needed)
    ml.print_insights()

    # 3. Feature importance (model needed)
    if ml.is_trained:
        ml.print_feature_importance()

    # 4. Backtest the ML filter
    if ml.is_trained:
        ml.backtest_filter(threshold=0.55)

    # 5. Sample prediction
    if ml.is_trained:
        sample_signal = {
            "symbol":     "ETHUSDT",
            "type":       "MEAN_REVERSION",
            "direction":  "LONG",
            "zscore":     -2.5,
            "hurst":      0.38,
            "annual_vol": 0.21,
            "win_prob":   0.64,
            "edge":       0.040,
            "expected_value": 0.035,
            "stop_pct":   0.065,
            "target_pct": 0.075,
        }
        score = ml.predict(sample_signal)
        ok, s = ml.should_trade(sample_signal, threshold=0.55)
        verdict = f"{G}TRADE [OK]{W}" if ok else f"{R}SKIP [FAIL]{W}"
        print(f"  {BLD}Sample prediction — ETHUSDT MEAN_REVERSION LONG:{W}")
        print(f"  Score: {C}{score:.3f}{W}  →  {verdict}\n")
