# btc-rough-vol

Is Bitcoin's volatility rough?

Gatheral, Jaisson & Rosenbaum (2018) showed that realized volatility across
equity indices behaves like a fractional Brownian motion with Hurst exponent
**H ≈ 0.1** — far rougher than the H = 0.5 you'd expect from a standard
diffusion. This repo applies the same estimation machinery to **BTC**.

No proprietary signal here — just open methodology, applied to a public,
notoriously turbulent market.

## What's inside

- `src/hurst.py` — two independent Hurst estimators (Rescaled Range, DFA),
  cross-validated against each other
- `src/realized_vol.py` — realized volatility + jump-robust bipower variation
  on intraday BTC returns
- `src/data.py` — Binance public klines fetcher, no API key required
- `demo.py` — full pipeline on synthetic data (run this first, no network needed)

## Quickstart

```bash
pip install -r requirements.txt
python demo.py
```

Then point it at real BTC:

```python
from src.data import fetch_klines_range
from src.realized_vol import log_returns, realized_volatility, log_vol_series
from src.hurst import hurst_dfa, rough_vol_diagnosis

df = fetch_klines_range("BTCUSDT", "1m", "2026-01-01", "2026-06-01")
rets = log_returns(df["close"])
rv = realized_volatility(rets, window="15min")
h, diag = hurst_dfa(log_vol_series(rv))
print(h, rough_vol_diagnosis(h), diag["r2"])
```

## Why it matters

If BTC's vol is rough (H well below 0.5), classical stochastic vol models
(Heston, SABR) misprice short-dated options — they assume smoother vol paths
than the market actually has. Rough vol models (rBergomi, and Rosenbaum's
own work) exist precisely to close that gap. This repo doesn't build the
pricing model — it answers the prior question: does BTC even qualify?

## Method notes

- R/S is the classical estimator, sensitive to short samples and trends
- DFA (order-1 detrending) is more robust on non-stationary series — the
  realistic case for crypto vol, which regime-shifts constantly
- Both are reported together; disagreement between them is itself a
  diagnostic (not just noise to average away)

## Not included

Trading signals, calibrated pricing models, or anything that touches
live capital. This is estimation methodology only.

## License

MIT
