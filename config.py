"""
QUANT AGENT - Configuration
============================
All settings in one place. Edit these before running.
"""

#
# CAPITAL SETTINGS
#
TOTAL_CAPITAL = 500.0          # Your starting capital in USD

CAPITAL_ALLOCATION = {
    "polymarket":  0.40,       # 40% → prediction market arb
    "crypto":      0.40,       # 40% → crypto signals
    "stocks":      0.10,       # 10% → stock signals
    "reserve":     0.10,       # 10% → always kept as cash buffer
}

#
# RISK CONTROLS (DO NOT LOOSEN THESE)
#
MAX_LOSS_PER_TRADE  = 0.005    # 0.5% of capital per trade
MAX_DAILY_LOSS      = 0.02     # 2% daily kill switch
MAX_DRAWDOWN        = 0.08     # 8% → pause all trading
MIN_EDGE_REQUIRED   = 0.03     # 3% minimum net edge after costs
MIN_WIN_PROBABILITY = 0.60     # 60% minimum win rate to enter
KELLY_FRACTION      = 0.25     # Quarter-Kelly (safest sizing)

#
# PAPER TRADING MODE (START HERE)
#
PAPER_TRADING = True           # ← Set False only after 90 days profitable paper trading
PAPER_CAPITAL = 500.0          # Simulated capital

#
# API KEYS (Add yours here)
#
BINANCE_API_KEY     = ""       # https://binance.com
BINANCE_SECRET      = ""
COINBASE_API_KEY    = ""       # https://coinbase.com
COINBASE_SECRET     = ""
ALPACA_API_KEY      = ""       # https://alpaca.markets (free paper trading)
ALPACA_SECRET       = ""
ALPACA_BASE_URL     = "https://paper-api.alpaca.markets"  # paper trading URL

# Polymarket uses public API — no key needed for scanning
POLYMARKET_API      = "https://gamma-api.polymarket.com"
POLYMARKET_CLOB_API = "https://clob.polymarket.com"

#
# STRATEGY ENABLES  ← data-driven kill switches
#
ENABLE_MEAN_REVERSION = True # 62.6% win rate, +$104 [OK]
ENABLE_MOMENTUM = True # 71.7% win rate, +$72 [OK]
ENABLE_FUNDING_ARB = False # 24.5% win rate, -$40 [FAIL] DISABLED by data
ENABLE_POLYMARKET     = True   # not enough data yet — keep enabled
ENABLE_STOCKS         = False  # scanner not built yet

# ML GATE — use ML confidence score as position size multiplier
ML_GATE_ENABLED       = True   # multiply size by ml.predict(signal)
ML_GATE_THRESHOLD     = 0.55   # skip trade if ML score < this (65.2% CV accuracy)

#
# SIGNAL THRESHOLDS
#
ZSCORE_ENTRY        = 2.0      # Enter when Z-score crosses ±2.0
ZSCORE_EXIT         = 0.3      # Exit when Z-score returns to ±0.3
ZSCORE_STOP         = 3.5      # Stop loss at ±3.5 (model may be broken)
MOMENTUM_LOOKBACK   = 20       # Days for momentum signal
MEAN_REV_LOOKBACK   = 30       # Days for mean reversion
GARCH_LOOKBACK      = 60       # Days for GARCH vol estimation

#
# EXECUTION SETTINGS
#
MAX_POSITION_PCT    = 0.10     # Max 10% of capital in one trade
MIN_LIQUIDITY_MULT  = 5        # Order book must be 5x your order size
SLIPPAGE_ESTIMATE   = 0.001    # 0.1% estimated slippage
COMMISSION_RATE     = 0.001    # 0.1% commission estimate

#
# DASHBOARD SETTINGS
#
DASHBOARD_REFRESH   = 60       # Seconds between dashboard updates
LOG_LEVEL           = "INFO"
LOG_FILE            = "quant_agent.log"
