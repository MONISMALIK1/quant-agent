"""
CORE MATH ENGINE
=================
Every formula a quant trader uses — implemented cleanly.
Each function has a plain-English explanation of what it does
and when to use it.
"""

import numpy as np
from scipy import stats
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


#
# 1. KELLY CRITERION — How much to bet
#

def kelly_criterion(
    win_probability: float,
    win_payout: float,
    loss_payout: float = 1.0,
    fraction: float = 0.25
) -> dict:
    """
    THE most important formula for position sizing.
    Tells you what % of your bankroll to bet.

    Args:
        win_probability: Your estimated P(win), e.g. 0.65
        win_payout: How much you win per $1 bet, e.g. 1.5
        loss_payout: How much you lose per $1 bet (usually 1.0)
        fraction: Safety multiplier — 0.25 = quarter-Kelly (recommended)

    Returns:
        dict with full_kelly, safe_kelly, dollar_amount guidance
    """
    p = win_probability
    q = 1 - p
    b = win_payout / loss_payout

    # Full Kelly formula: f* = (bp - q) / b
    if b <= 0:
        return {"full_kelly": 0, "safe_kelly": 0, "recommendation": "No edge"}

    full_kelly = (b * p - q) / b
    full_kelly = max(0, full_kelly)          # Never bet negative
    safe_kelly = full_kelly * fraction       # Quarter-Kelly default

    # Expected Value check
    ev = p * win_payout - q * loss_payout

    return {
        "full_kelly": round(full_kelly, 4),
        "safe_kelly": round(safe_kelly, 4),
        "expected_value": round(ev, 4),
        "edge_exists": ev > 0,
        "explanation": (
            f"Full Kelly says bet {full_kelly:.1%} of bankroll. "
            f"Safe (quarter-Kelly) says bet {safe_kelly:.1%}. "
            f"EV per dollar = ${ev:.3f}"
        )
    }


def kelly_binary_market(
    your_probability: float,
    market_price: float,
    fraction: float = 0.25
) -> dict:
    """
    Kelly sizing specifically for binary prediction markets (Polymarket YES/NO).

    Args:
        your_probability: What YOU think the true probability is
        market_price: Current market price (e.g. $0.40 = 40%)
        fraction: Safety multiplier

    Returns:
        Bet sizing and edge analysis
    """
    p = your_probability
    market_p = market_price

    # Edge = your probability minus market probability
    edge = p - market_p

    if edge <= 0:
        return {
            "edge": edge,
            "bet_fraction": 0,
            "recommendation": "NO EDGE — skip this trade",
            "explanation": f"Market already prices this at {market_p:.1%}, you think {p:.1%}. No advantage."
        }

    # Kelly for binary market
    # If YES: you pay market_price, win 1.0 (net: 1-market_price)
    # If NO:  you lose market_price
    b = (1 - market_price) / market_price  # net odds
    full_kelly = (b * p - (1-p)) / b
    safe_kelly = max(0, full_kelly * fraction)

    ev = p * (1 - market_price) - (1 - p) * market_price

    return {
        "edge": round(edge, 4),
        "ev_per_dollar": round(ev, 4),
        "full_kelly": round(max(0, full_kelly), 4),
        "safe_kelly": round(safe_kelly, 4),
        "recommendation": "TRADE" if ev > 0.02 else "MARGINAL",
        "explanation": (
            f"Market: {market_p:.1%} | Your model: {p:.1%} | Edge: {edge:.1%}\n"
            f"EV = ${ev:.3f} per $1 bet | Bet {safe_kelly:.1%} of allocation"
        )
    }


#
# 2. BAYESIAN UPDATING — Update your belief with new info
#

def bayesian_update(
    prior: float,
    likelihood_if_true: float,
    likelihood_if_false: float
) -> dict:
    """
    Update your probability estimate when new information arrives.
    This is how you should think about every news event, every data point.

    Example: You think there's 60% chance of YES.
    A new poll comes out that's more consistent with YES.
    How much should you update?

    Args:
        prior: Your current belief P(A), e.g. 0.60
        likelihood_if_true: P(evidence | A is true), e.g. 0.80
        likelihood_if_false: P(evidence | A is false), e.g. 0.30

    Returns:
        Updated probability (posterior)
    """
    # Bayes theorem: P(A|E) = P(E|A) * P(A) / P(E)
    numerator   = likelihood_if_true * prior
    denominator = (likelihood_if_true * prior) + (likelihood_if_false * (1 - prior))

    if denominator == 0:
        return {"posterior": prior, "update": 0}

    posterior = numerator / denominator
    update    = posterior - prior

    return {
        "prior":     round(prior, 4),
        "posterior": round(posterior, 4),
        "update":    round(update, 4),
        "direction": "↑ Bullish update" if update > 0 else "↓ Bearish update",
        "explanation": (
            f"Before: {prior:.1%} → After new info: {posterior:.1%} "
            f"(shift of {update:+.1%})"
        )
    }


#
# 3. Z-SCORE — Is price too far from normal?
#

def calculate_zscore(
    prices: List[float],
    lookback: int = 30
) -> dict:
    """
    Measures how far the current price is from its recent average.
    Used for mean reversion strategies.

    Z > +2.0 → Price is HIGH  → Sell signal
    Z < -2.0 → Price is LOW   → Buy signal
    Z near 0 → Normal range   → Exit position

    Args:
        prices: List of prices (most recent last)
        lookback: How many periods to compute rolling mean/std

    Returns:
        Current Z-score and trading signal
    """
    if len(prices) < lookback:
        return {"zscore": 0, "signal": "INSUFFICIENT_DATA"}

    window = prices[-lookback:]
    mean   = np.mean(window)
    std    = np.std(window)

    if std == 0:
        return {"zscore": 0, "signal": "NO_VOLATILITY"}

    current_price = prices[-1]
    zscore = (current_price - mean) / std

    # Determine signal
    if zscore > 3.5:
        signal = "STRONG_SELL (potential stop-loss trigger)"
    elif zscore > 2.0:
        signal = "SELL / SHORT"
    elif zscore > 0.5:
        signal = "NEUTRAL (slightly above mean)"
    elif zscore > -0.5:
        signal = "EXIT (back to mean)"
    elif zscore > -2.0:
        signal = "NEUTRAL (slightly below mean)"
    elif zscore > -3.5:
        signal = "BUY / LONG"
    else:
        signal = "STRONG_BUY (potential stop-loss trigger)"

    return {
        "zscore":        round(zscore, 3),
        "current_price": current_price,
        "mean":          round(mean, 4),
        "std":           round(std, 4),
        "signal":        signal,
        "pct_from_mean": round((current_price - mean) / mean * 100, 2)
    }


def calculate_spread_zscore(
    asset_a: List[float],
    asset_b: List[float],
    hedge_ratio: Optional[float] = None,
    lookback: int = 30
) -> dict:
    """
    Pairs trading Z-score — for cointegrated assets.
    Used when two assets move together but have temporarily diverged.

    Args:
        asset_a: Price series of asset A
        asset_b: Price series of asset B
        hedge_ratio: β from regression (auto-calculated if None)
        lookback: Rolling window for Z-score

    Returns:
        Spread Z-score and pairs trading signal
    """
    min_len = min(len(asset_a), len(asset_b))
    a = np.array(asset_a[-min_len:])
    b = np.array(asset_b[-min_len:])

    # Auto-calculate hedge ratio via OLS if not provided
    if hedge_ratio is None:
        hedge_ratio = np.cov(a, b)[0, 1] / np.var(b)

    spread = a - hedge_ratio * b

    z = calculate_zscore(spread.tolist(), lookback)
    z["hedge_ratio"] = round(hedge_ratio, 4)
    z["spread"] = round(spread[-1], 4)

    return z


#
# 4. HURST EXPONENT — Is this market trending or mean-reverting?
#

def hurst_exponent(prices: List[float]) -> dict:
    """
    Tells you whether a price series is:
    - Random (H ≈ 0.5) → No strategy works well
    - Trending (H > 0.5) → Use momentum strategy
    - Mean-reverting (H < 0.5) → Use pairs/reverting strategy

    Args:
        prices: Price series (at least 100 data points recommended)

    Returns:
        Hurst exponent and strategy recommendation
    """
    if len(prices) < 20:
        return {"hurst": 0.5, "regime": "UNKNOWN", "strategy": "NEED_MORE_DATA"}

    prices = np.array(prices)
    lags = range(2, min(len(prices) // 2, 100))
    tau  = []

    for lag in lags:
        tau.append(np.std(np.subtract(prices[lag:], prices[:-lag])))

    if len(tau) < 2 or np.any(np.array(tau) <= 0):
        return {"hurst": 0.5, "regime": "UNKNOWN", "strategy": "INDETERMINATE"}

    poly  = np.polyfit(np.log(list(lags)), np.log(tau), 1)
    hurst = poly[0]

    if hurst < 0.4:
        regime   = "STRONG_MEAN_REVERSION"
        strategy = "Pairs Trading / Stat-Arb / Z-score Mean Reversion"
    elif hurst < 0.5:
        regime   = "WEAK_MEAN_REVERSION"
        strategy = "Short-term Mean Reversion"
    elif hurst < 0.55:
        regime   = "RANDOM_WALK"
        strategy = "Market Making / Arb only — no directional edge"
    elif hurst < 0.7:
        regime   = "WEAK_TRENDING"
        strategy = "Momentum / Trend Following"
    else:
        regime   = "STRONG_TRENDING"
        strategy = "Strong Momentum / Trend Following"

    return {
        "hurst":    round(hurst, 4),
        "regime":   regime,
        "strategy": strategy,
        "explanation": f"H={hurst:.3f} → {regime} → Best: {strategy}"
    }


#
# 5. GARCH — Forecast tomorrow's volatility
#

def garch_volatility_estimate(
    returns: List[float],
    omega: float = 0.000001,
    alpha: float = 0.1,
    beta:  float = 0.85
) -> dict:
    """
    GARCH(1,1) — The industry standard for volatility forecasting.
    Used to:
    - Adjust position sizes (reduce size when vol is high)
    - Price options
    - Set stop-loss distances

    Args:
        returns: List of daily returns (e.g. [0.01, -0.02, 0.005, ...])
        omega, alpha, beta: GARCH parameters (alpha+beta should be < 1)

    Returns:
        Current vol estimate, forecast, and regime
    """
    if len(returns) < 10:
        return {"current_vol": 0, "annual_vol": 0, "regime": "UNKNOWN"}

    returns = np.array(returns)

    # Ensure stationarity
    if alpha + beta >= 1:
        beta = 0.85
        alpha = 0.10

    # Fit GARCH recursively
    n = len(returns)
    sigma2 = np.zeros(n)
    sigma2[0] = np.var(returns)

    for t in range(1, n):
        sigma2[t] = omega + alpha * returns[t-1]**2 + beta * sigma2[t-1]

    current_sigma2 = sigma2[-1]

    # One-step-ahead forecast
    forecast_sigma2 = omega + alpha * returns[-1]**2 + beta * current_sigma2

    # Long-run variance
    long_run_var = omega / (1 - alpha - beta) if (alpha + beta) < 1 else current_sigma2

    current_daily_vol  = np.sqrt(current_sigma2)
    forecast_daily_vol = np.sqrt(forecast_sigma2)
    annual_vol = current_daily_vol * np.sqrt(252)

    if annual_vol < 0.15:
        regime = "LOW_VOL — Normal sizing"
    elif annual_vol < 0.35:
        regime = "MEDIUM_VOL — Slight size reduction"
    elif annual_vol < 0.60:
        regime = "HIGH_VOL — Reduce position size 50%"
    else:
        regime = "EXTREME_VOL — Reduce to 25% or stay out"

    # Vol-adjusted sizing multiplier
    target_annual_vol   = 0.20
    sizing_multiplier   = min(1.0, target_annual_vol / annual_vol)

    return {
        "current_daily_vol":  round(current_daily_vol, 6),
        "forecast_daily_vol": round(forecast_daily_vol, 6),
        "annual_vol":         round(annual_vol, 4),
        "long_run_vol":       round(np.sqrt(long_run_var) * np.sqrt(252), 4),
        "regime":             regime,
        "sizing_multiplier":  round(sizing_multiplier, 3),
        "persistence":        round(alpha + beta, 4),
        "explanation": (
            f"Today's vol: {current_daily_vol:.2%}/day ({annual_vol:.1%}/year)\n"
            f"Tomorrow forecast: {forecast_daily_vol:.2%}/day\n"
            f"Sizing multiplier: {sizing_multiplier:.2f}x (1.0 = full, 0.5 = half)"
        )
    }


#
# 6. VALUE AT RISK (VaR) — Worst case loss estimate
#

def value_at_risk(
    portfolio_value: float,
    returns: List[float],
    confidence: float = 0.95,
    horizon_days: int = 1
) -> dict:
    """
    VaR answers: "How much can I lose on my worst 5% of days?"

    Args:
        portfolio_value: Current portfolio in dollars
        returns: Historical daily returns
        confidence: 0.95 = 95% VaR (5% chance of exceeding this loss)
        horizon_days: Forecast horizon (1 = daily VaR)

    Returns:
        VaR in dollars and %, plus CVaR (expected loss in worst cases)
    """
    if len(returns) < 30:
        # Use parametric VaR if insufficient history
        vol = 0.02  # Assume 2% daily vol
        var_pct = stats.norm.ppf(1 - confidence) * vol * np.sqrt(horizon_days)
    else:
        returns = np.array(returns)
        var_pct = np.percentile(returns, (1 - confidence) * 100) * np.sqrt(horizon_days)

    var_dollar = portfolio_value * abs(var_pct)

    # CVaR (Expected Shortfall) — average loss BEYOND VaR
    if len(returns) >= 30:
        returns_arr = np.array(returns)
        threshold   = np.percentile(returns_arr, (1 - confidence) * 100)
        tail_losses = returns_arr[returns_arr <= threshold]
        cvar_pct    = abs(np.mean(tail_losses)) * np.sqrt(horizon_days) if len(tail_losses) > 0 else abs(var_pct) * 1.4
    else:
        cvar_pct = abs(var_pct) * 1.4

    cvar_dollar = portfolio_value * cvar_pct

    return {
        "var_pct":     round(var_pct, 4),
        "var_dollar":  round(var_dollar, 2),
        "cvar_pct":    round(cvar_pct, 4),
        "cvar_dollar": round(cvar_dollar, 2),
        "confidence":  confidence,
        "horizon":     horizon_days,
        "explanation": (
            f"{confidence:.0%} VaR: You will NOT lose more than "
            f"${var_dollar:.2f} ({abs(var_pct):.2%}) on {horizon_days} day(s) "
            f"with {confidence:.0%} probability.\n"
            f"CVaR (avg of worst days): ${cvar_dollar:.2f}"
        )
    }


#
# 7. SHARPE RATIO & PERFORMANCE METRICS
#

def performance_metrics(
    returns: List[float],
    risk_free_rate: float = 0.05
) -> dict:
    """
    The complete performance scorecard.
    What every fund manager tracks daily.

    Args:
        returns: List of daily returns
        risk_free_rate: Annual risk-free rate (default 5%)

    Returns:
        Sharpe, Sortino, Calmar, win rate, and more
    """
    if len(returns) < 5:
        return {"error": "Need at least 5 returns"}

    r = np.array(returns)
    daily_rf = risk_free_rate / 252
    excess   = r - daily_rf

    # Sharpe Ratio
    sharpe = np.mean(excess) / np.std(r) * np.sqrt(252) if np.std(r) > 0 else 0

    # Sortino Ratio (only penalizes downside vol)
    downside = r[r < daily_rf]
    sortino_std = np.std(downside) if len(downside) > 1 else np.std(r)
    sortino = np.mean(excess) / sortino_std * np.sqrt(252) if sortino_std > 0 else 0

    # Calmar Ratio (return / max drawdown)
    cumulative    = np.cumprod(1 + r)
    rolling_max   = np.maximum.accumulate(cumulative)
    drawdowns     = (cumulative - rolling_max) / rolling_max
    max_drawdown  = abs(min(drawdowns)) if len(drawdowns) > 0 else 0
    annual_return = np.mean(r) * 252
    calmar        = annual_return / max_drawdown if max_drawdown > 0 else 0

    # Win Rate & Expectancy
    wins     = r[r > 0]
    losses   = r[r < 0]
    win_rate = len(wins) / len(r)

    avg_win  = np.mean(wins)  if len(wins)   > 0 else 0
    avg_loss = abs(np.mean(losses)) if len(losses) > 0 else 0
    expectancy = win_rate * avg_win - (1 - win_rate) * avg_loss

    # Grade the system
    if sharpe >= 3.0:
        grade = "A+ (Exceptional — Renaissance territory)"
    elif sharpe >= 2.0:
        grade = "A  (Excellent — institutional quality)"
    elif sharpe >= 1.5:
        grade = "B+ (Good — better than most funds)"
    elif sharpe >= 1.0:
        grade = "B  (Acceptable — keep refining)"
    elif sharpe >= 0.5:
        grade = "C  (Marginal — needs improvement)"
    else:
        grade = "F  (Not tradeable — fix or discard)"

    return {
        "sharpe_ratio":  round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "calmar_ratio":  round(calmar, 3),
        "annual_return": round(annual_return, 4),
        "max_drawdown":  round(max_drawdown, 4),
        "win_rate":      round(win_rate, 4),
        "avg_win":       round(avg_win, 6),
        "avg_loss":      round(avg_loss, 6),
        "win_loss_ratio": round(avg_win / avg_loss, 3) if avg_loss > 0 else 999,
        "expectancy":    round(expectancy, 6),
        "total_trades":  len(r),
        "grade":         grade,
    }


#
# 8. COINTEGRATION TEST — Do these two assets move together?
#

def cointegration_test(
    series_a: List[float],
    series_b: List[float]
) -> dict:
    """
    Tests if two price series are cointegrated (move together long-term).
    Cointegration = the foundation of pairs trading.

    p-value < 0.05 → Cointegrated → Pairs trade is valid
    p-value > 0.05 → Not cointegrated → Don't pairs trade these

    Args:
        series_a: Price series A
        series_b: Price series B

    Returns:
        Test result, hedge ratio, and trading guidance
    """
    from numpy.linalg import lstsq

    min_len = min(len(series_a), len(series_b))
    a = np.array(series_a[-min_len:])
    b = np.array(series_b[-min_len:])

    # Step 1: OLS regression A = β*B + ε
    B_matrix = np.column_stack([b, np.ones(len(b))])
    result   = lstsq(B_matrix, a, rcond=None)
    beta     = result[0][0]
    spread   = a - beta * b

    # Step 2: ADF test on spread
    # Manual ADF (Dickey-Fuller)
    delta_spread = np.diff(spread)
    lag_spread   = spread[:-1]

    # OLS: Δspread = γ * spread[-1] + ε
    B2 = np.column_stack([lag_spread, np.ones(len(lag_spread))])
    result2 = lstsq(B2, delta_spread, rcond=None)
    gamma   = result2[0][0]

    # t-statistic
    residuals = delta_spread - B2 @ result2[0]
    se        = np.sqrt(np.sum(residuals**2) / (len(residuals) - 2))
    X_var     = np.sum((lag_spread - np.mean(lag_spread))**2)
    t_stat    = gamma / (se / np.sqrt(X_var)) if (se > 0 and X_var > 0) else 0

    # Approximate p-value using Engle-Granger critical values
    # Critical values: 1%: -3.90, 5%: -3.34, 10%: -3.04
    if t_stat < -3.90:
        p_value   = 0.01
        cointegrated = True
        confidence   = "99%"
    elif t_stat < -3.34:
        p_value   = 0.05
        cointegrated = True
        confidence   = "95%"
    elif t_stat < -3.04:
        p_value   = 0.10
        cointegrated = True
        confidence   = "90%"
    else:
        p_value   = 0.50
        cointegrated = False
        confidence   = "Not significant"

    # Half-life of mean reversion
    half_life = -np.log(2) / gamma if gamma < 0 else float('inf')

    return {
        "cointegrated":   cointegrated,
        "t_statistic":    round(t_stat, 4),
        "p_value":        p_value,
        "confidence":     confidence,
        "hedge_ratio":    round(beta, 4),
        "half_life_days": round(half_life, 1) if half_life != float('inf') else "∞",
        "spread_mean":    round(np.mean(spread), 4),
        "spread_std":     round(np.std(spread), 4),
        "recommendation": (
            f"[OK] PAIRS TRADE VALID — Hold for ~{half_life:.0f} days average"
            if cointegrated else
            "[FAIL] NOT COINTEGRATED — Do not pairs trade these assets"
        )
    }


#
# 9. EXPECTED VALUE — Is this trade worth taking?
#

def expected_value(
    probability: float,
    payout_win: float,
    cost_lose: float,
    transaction_costs: float = 0.002
) -> dict:
    """
    The fundamental filter: only take trades with positive EV.

    Args:
        probability: Your estimated win probability
        payout_win: Net profit if you win (after costs)
        cost_lose: Amount lost if you lose
        transaction_costs: Total friction costs (spread + commission + slippage)

    Returns:
        EV, verdict, and minimum edge required
    """
    gross_ev = probability * payout_win - (1 - probability) * cost_lose
    net_ev   = gross_ev - transaction_costs

    if net_ev > 0.05:
        verdict = "STRONG TRADE [OK]"
    elif net_ev > 0.02:
        verdict = "GOOD TRADE [OK]"
    elif net_ev > 0.005:
        verdict = "MARGINAL [WARN]"
    elif net_ev > 0:
        verdict = "THIN EDGE — costs may kill it [WARN]"
    else:
        verdict = "NEGATIVE EV — DO NOT TRADE [FAIL]"

    # Breakeven probability
    breakeven_p = (cost_lose + transaction_costs) / (payout_win + cost_lose)

    return {
        "gross_ev":      round(gross_ev, 4),
        "net_ev":        round(net_ev, 4),
        "verdict":       verdict,
        "breakeven_p":   round(breakeven_p, 4),
        "edge_over_breakeven": round(probability - breakeven_p, 4),
        "explanation": (
            f"EV = {probability:.1%} × ${payout_win:.3f} - "
            f"{1-probability:.1%} × ${cost_lose:.3f} - ${transaction_costs:.3f} costs\n"
            f"Net EV = ${net_ev:.4f} per $1 risked\n"
            f"Breakeven probability: {breakeven_p:.1%} | Yours: {probability:.1%}"
        )
    }


#
# 10. MOMENTUM SIGNAL — Is price trending?
#

def momentum_signal(
    prices: List[float],
    lookback: int = 20,
    vol_adjust: bool = True
) -> dict:
    """
    Time-series momentum — the core of trend following.
    Used by most macro hedge funds.

    Signal = (recent return) / (volatility) — volatility-adjusted

    Args:
        prices: Price series
        lookback: Momentum window in days
        vol_adjust: Whether to normalize by volatility

    Returns:
        Momentum signal and strength
    """
    if len(prices) < lookback + 5:
        return {"signal": 0, "direction": "UNKNOWN", "strength": "WEAK"}

    prices = np.array(prices)
    returns = np.diff(np.log(prices))

    # Raw momentum = log return over lookback period
    momentum_return = np.log(prices[-1] / prices[-lookback-1])

    if vol_adjust and len(returns) >= lookback:
        vol = np.std(returns[-lookback:]) * np.sqrt(252)
        signal = momentum_return / vol if vol > 0 else momentum_return
    else:
        signal = momentum_return

    # Classify signal
    if signal > 1.5:
        direction = "STRONG_UP"
        action    = "BUY / LONG"
    elif signal > 0.5:
        direction = "MODERATE_UP"
        action    = "BUY / LONG (smaller size)"
    elif signal > -0.5:
        direction = "NEUTRAL"
        action    = "HOLD / NO NEW POSITION"
    elif signal > -1.5:
        direction = "MODERATE_DOWN"
        action    = "SELL / SHORT (smaller size)"
    else:
        direction = "STRONG_DOWN"
        action    = "SELL / SHORT"

    return {
        "signal":          round(signal, 4),
        "raw_return":      round(momentum_return, 4),
        "direction":       direction,
        "action":          action,
        "lookback_days":   lookback,
        "price_change_pct": round((prices[-1] / prices[-lookback-1] - 1) * 100, 2)
    }
