"""
End-to-end demo on synthetic data — proves the pipeline before you
point it at live BTC klines via src/data.py.

Run: python demo.py
"""
import numpy as np
import pandas as pd
from src.realized_vol import log_returns, realized_volatility, log_vol_series
from src.hurst import hurst_rs, hurst_dfa, rough_vol_diagnosis

np.random.seed(7)

# Simulate a price path with a fast mean-reverting log-vol (OU process) —
# stationary by construction, so the Hurst estimate is well-posed.
n = 50_000
t = pd.date_range("2026-01-01", periods=n, freq="1min")

kappa, theta, eta = 0.02, np.log(0.0006), 0.15  # fast reversion, low vol-of-vol
log_vol = np.zeros(n)
log_vol[0] = theta
for i in range(1, n):
    log_vol[i] = log_vol[i-1] + kappa * (theta - log_vol[i-1]) + eta * np.random.randn()
vol_state = np.exp(log_vol)

returns = np.random.randn(n) * vol_state
prices = pd.Series(60000 * np.exp(np.cumsum(returns)), index=t)

rets = log_returns(prices)
rv = realized_volatility(rets, window="15min")
log_rv = log_vol_series(rv)

h_rs, diag_rs = hurst_rs(log_rv)
h_dfa, diag_dfa = hurst_dfa(log_rv)

print(f"N realized-vol observations: {len(log_rv)}")
print(f"Hurst (R/S):  H = {h_rs:.3f}  (R² = {diag_rs.get('r2', float('nan')):.3f})  -> {rough_vol_diagnosis(h_rs)}")
print(f"Hurst (DFA):  H = {h_dfa:.3f}  (R² = {diag_dfa.get('r2', float('nan')):.3f})  -> {rough_vol_diagnosis(h_dfa)}")
print()
print("Swap in real BTC data: src/data.py::fetch_klines_range('BTCUSDT', '1m', start, end)")
