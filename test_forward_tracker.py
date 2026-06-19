"""
FORWARD TRACKER — regression tests
==================================
Proves the multi-session forward tracker's mechanics WITHOUT waiting real days
and WITHOUT touching the production database. Uses an isolated temp DB.

Locks in:
  - a SHORT position closes at STOP_LOSS when price rises past the stop
  - a LONG  position closes at STOP_LOSS when price falls past the stop
  - a LONG  position closes at TREND_EXIT when price drops below MA30
  - a SHORT position closes at TREND_EXIT when price rises above MA30
  - a position TIMEOUTs after MAX_HOLD_DAYS
  - P&L sign is correct (short profits when price falls)
  - asset-aware signal thresholds (crypto vs forex)
  - the one-tick-per-day cadence guard
"""
import os, sys, json, tempfile, sqlite3
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Isolate the DB BEFORE importing the module-level DB_PATH users
import core.forward_tracker as ft_mod

W="\033[0m"; G="\033[92m"; R="\033[91m"; Y="\033[93m"
passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  {G}[PASS]{W} {name}  {Y}{detail}{W}")
    else:    failed += 1; print(f"  {R}[FAIL]{W} {name}  {Y}{detail}{W}")

# Point the tracker at a throwaway DB
tmp = tempfile.mkdtemp()
ft_mod.DB_PATH = os.path.join(tmp, "test.db")

from core.forward_tracker import ForwardTracker, HARD_STOP_PCT, MAX_HOLD_DAYS

ft = ForwardTracker()

def _insert(symbol, direction, entry_price, entry_date, size=50.0):
    stop = (entry_price*(1-HARD_STOP_PCT) if direction=="LONG"
            else entry_price*(1+HARD_STOP_PCT))
    con = sqlite3.connect(ft_mod.DB_PATH)
    con.execute("INSERT INTO forward_positions (symbol,asset_class,direction,status,"
                "entry_date,entry_price,size,stop_pct,stop_price,win_prob,ret_30) "
                "VALUES (?,?,?,'OPEN',?,?,?,?,?,?,?)",
                (symbol,"crypto",direction,entry_date,entry_price,size,
                 HARD_STOP_PCT,stop,0.62,-0.2))
    con.commit(); con.close()

def _get(symbol):
    con = sqlite3.connect(ft_mod.DB_PATH); con.row_factory=sqlite3.Row
    r = con.execute("SELECT * FROM forward_positions WHERE symbol=? ORDER BY id DESC LIMIT 1",
                    (symbol,)).fetchone()
    con.close()
    return dict(r) if r else None

def _clear():
    con = sqlite3.connect(ft_mod.DB_PATH)
    con.execute("DELETE FROM forward_positions"); con.commit(); con.close()

today = date.today().isoformat()
yest  = (date.today()-timedelta(days=2)).isoformat()

print("\n=== EXIT MECHANICS ===")

# 1. SHORT stop-loss: price rises 12% past entry (>10% stop)
_clear(); _insert("ETHUSDT","SHORT",100.0,yest)
mkt = {"ETHUSDT": {"price":112.0,"ma30":105.0,"asset":"crypto","closes":[]}}
closed = ft._manage_open_positions(mkt, today)
p = _get("ETHUSDT")
check("SHORT closes STOP_LOSS when price spikes past stop",
      p["status"]=="CLOSED" and p["exit_reason"]=="STOP_LOSS", f"reason={p['exit_reason']}")
check("SHORT stop-loss P&L is negative", p["net_pnl"]<0, f"pnl={p['net_pnl']}")

# 2. LONG stop-loss: price falls 12% below entry
_clear(); _insert("BTCUSDT","LONG",100.0,yest)
mkt = {"BTCUSDT": {"price":88.0,"ma30":95.0,"asset":"crypto","closes":[]}}
ft._manage_open_positions(mkt, today)
p = _get("BTCUSDT")
check("LONG closes STOP_LOSS when price drops past stop",
      p["status"]=="CLOSED" and p["exit_reason"]=="STOP_LOSS", f"reason={p['exit_reason']}")

# 3. LONG trend-exit: price below MA30 but above stop
_clear(); _insert("SOLUSDT","LONG",100.0,yest)
mkt = {"SOLUSDT": {"price":97.0,"ma30":99.0,"asset":"crypto","closes":[]}}  # -3%, above 10% stop
ft._manage_open_positions(mkt, today)
p = _get("SOLUSDT")
check("LONG closes TREND_EXIT when price < MA30 (no stop hit)",
      p["status"]=="CLOSED" and p["exit_reason"]=="TREND_EXIT", f"reason={p['exit_reason']}")

# 4. SHORT trend-exit: price above MA30 but below stop
_clear(); _insert("AVAXUSDT","SHORT",100.0,yest)
mkt = {"AVAXUSDT": {"price":103.0,"ma30":101.0,"asset":"crypto","closes":[]}}  # +3%, below 10% stop
ft._manage_open_positions(mkt, today)
p = _get("AVAXUSDT")
check("SHORT closes TREND_EXIT when price > MA30 (no stop hit)",
      p["status"]=="CLOSED" and p["exit_reason"]=="TREND_EXIT", f"reason={p['exit_reason']}")

# 5. SHORT winner P&L positive: price falls, exits via trend (price>ma30 won't trigger);
#    use a stop-free profitable close via TREND_EXIT path on a SHORT needs price>ma30.
#    Instead verify P&L sign on a profitable SHORT timeout.
_clear()
old = (date.today()-timedelta(days=MAX_HOLD_DAYS+1)).isoformat()
# SHORT entry 100, now 85 (+15% profit), price BELOW ma30 (90) so no trend-exit,
# and below the +10% stop (110) — so neither stop nor trend fires → TIMEOUT.
_insert("LINKUSDT","SHORT",100.0,old)
mkt = {"LINKUSDT": {"price":85.0,"ma30":90.0,"asset":"crypto","closes":[]}}
ft._manage_open_positions(mkt, today)
p = _get("LINKUSDT")
check("SHORT TIMEOUTs after MAX_HOLD_DAYS",
      p["status"]=="CLOSED" and p["exit_reason"]=="TIMEOUT", f"reason={p['exit_reason']}, held={p['days_held']}")
check("SHORT that fell 20% books a PROFIT", p["net_pnl"]>0, f"pnl={p['net_pnl']}")

# 6. position with no live price stays OPEN
_clear(); _insert("BNBUSDT","LONG",100.0,yest)
ft._manage_open_positions({}, today)  # empty market
p = _get("BNBUSDT")
check("position with no live price stays OPEN", p["status"]=="OPEN", f"status={p['status']}")

print("\n=== SIGNAL THRESHOLDS (asset-aware) ===")
# crypto needs big moves; a +3% move should NOT trigger crypto long
closes_small = [100.0]*51
closes_small[-1] = 103.0;
for i in range(-31,0): closes_small[i] = 100.0
closes_small[-1] = 103.0
sig = ft._signal("ETHUSDT", [100.0]*20 + [100.0]*11 + [101,101,101,101,101,101,101,101,101,103], "crypto")
check("crypto: +3% move does NOT trigger (needs +5%)", sig is None, f"sig={sig}")

# forex: build a clear +3% uptrend that should trigger forex long (>+2%)
fx = [1.00]*51
for i in range(51): fx[i] = 1.00 + 0.0007*i   # steady uptrend ~+3.5% over window
sig = ft._signal("EURUSD", fx, "forex")
check("forex: +3.5% uptrend triggers LONG (>+2%)",
      sig is not None and sig["direction"]=="LONG", f"sig={sig['direction'] if sig else None}")

print("\n=== CADENCE GUARD ===")
ft._meta_set("last_tick_date", today)
res = ft.tick(force=False)
check("second tick same day is skipped", res.get("skipped") is True, f"res={res.get('reason')}")

print(f"\n{'='*60}")
if failed==0:
    print(f"{G}  ALL {passed} FORWARD-TRACKER TESTS PASSED{W}")
else:
    print(f"{R}  {failed} FAILED, {passed} passed{W}")
print('='*60)
sys.exit(1 if failed else 0)
