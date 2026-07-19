# btc-rough-vol

Is Bitcoin's volatility rough?

Gatheral, Jaisson & Rosenbaum (2018) showed that realized volatility across
equity indices behaves like a fractional Brownian motion with Hurst exponent
**H ≈ 0.10** — far rougher than the H = 0.5 you'd expect from a standard
diffusion. This repo tests the same hypothesis on **BTC**.

**Finding:** H ≈ 0.12–0.13, consistent across three estimators, converged
95% bootstrap CIs on the full 18-month sample and both independent
9-month halves, and three window-size choices. Same order of magnitude as
GJR's equity number, marginally lower — full writeup in
[`ARTICLE.md`](ARTICLE.md).

No proprietary signal here — open methodology, applied to a public,
notoriously turbulent market.

## What's inside

- `src/hurst.py` — three Hurst estimators, cross-validated against each other:
  - **Structure function** — direct replication of GJR's method (regress
    log E|X(t+Δ)−X(t)| against log Δ, slope = H)
  - **DFA** (Detrended Fluctuation Analysis) — robust proxy estimator
  - **R/S** (Rescaled Range) — classical proxy estimator, known upward
    bias on short samples
  - Block-bootstrap confidence intervals for the structure-function
    estimate, with block-size sweep to expose (rather than hide) CI
    sensitivity
- `src/realized_vol.py` — realized volatility + jump-robust bipower
  variation on intraday BTC returns
- `src/data.py` — Binance public klines fetcher, no API key required
- `demo.py` — full pipeline on synthetic data, no network needed
- `results.py` — full analysis pipeline on real BTC data: robustness
  table, scaling plot, structure-function H with bootstrap CI sweep
- `ARTICLE.md` — the full writeup, all numbers sourced from `results.py`
  output

## Quickstart

```bash
pip install -r requirements.txt
python demo.py          # sanity check on synthetic data, no network
```

Then run on real BTC data:

```bash
python results.py --start 2026-01-01 --end 2026-07-01
```

Produces:
- `results/scaling_plot.png` — R/S and DFA log-log fits
- `results/bootstrap_ci.png` — structure-function H bootstrap distribution
- `results/robustness.csv` — H across 5min/15min/1h RV sampling
- `results/summary.txt` — full run summary

Optional flag to test window-size sensitivity:

```bash
python results.py --start 2026-01-01 --end 2026-07-01 --max-window 50
```

## Why it matters

If BTC's vol is rough (H well below 0.5), classical stochastic vol models
(Heston, SABR) misprice short-dated options — they assume smoother vol
paths than the market actually has. Rough vol models (rBergomi, and
Rosenbaum's own later work) exist precisely to close that gap. This repo
doesn't build the pricing model — it answers the prior question: does BTC
even qualify?

## Robustness results

| Sample | Period | H (structure function) | 95% CI (converged) |
|---|---|---|---|
| Full | Jan 2025 – Jul 2026 (18mo) | 0.127 | [0.122, 0.139] |
| First half | Jan 2025 – Oct 2025 (9mo) | 0.134 | [0.130, 0.152] |
| Second half | Oct 2025 – Jul 2026 (9mo) | 0.121 | [0.117, 0.138] |

All three CIs converged independently (block-size sweep confirmed
stability) and overlap tightly around H ≈ 0.12–0.13 — regime stability
with statistical backing, not just point-estimate agreement.

## Method notes

- **R/S and DFA run on differenced log-vol, not levels.** Both estimators
  internally cumulative-sum their input to reconstruct a path — feeding
  them a level series directly double-integrates and mechanically inflates
  H toward 1, regardless of the real dynamics. This is a documented pitfall,
  not a footnote: see the commit history for the debugging trail.
- **The structure function runs on the level series** (log-vol itself) —
  the correct input for that estimator, unlike R/S/DFA.
- **Bootstrap block size must exceed the process's real memory length,**
  or the CI is biased and won't even contain its own point estimate. The
  block-size sweep in `results.py` makes this visible instead of silently
  picking one value and reporting a falsely precise interval.
- R/S runs systematically higher than DFA and the structure function —
  expected, known small-sample bias — report the disagreement, don't
  average it away.

## Not included

Trading signals, calibrated pricing models, or anything that touches live
capital. This is estimation methodology only.

## License

MIT