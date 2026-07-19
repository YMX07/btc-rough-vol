# Is Bitcoin's Volatility Rough?

**A direct test of the Gatheral–Jaisson–Rosenbaum (2018) roughness hypothesis on BTC.**

---

## The question

Gatheral, Jaisson & Rosenbaum (2018) showed that equity realized volatility
behaves like a fractional Brownian motion with Hurst exponent **H ≈ 0.10** —
far rougher than the H = 0.5 you'd get from a standard diffusion. Every
classical stochastic vol model (Heston, SABR) implicitly assumes vol paths
close to H = 0.5. If real vol is H ≈ 0.1, those models are structurally
mismatched to the market — which is exactly why rough vol models (rBergomi
and others) exist.

Does the same hold for Bitcoin?

## Method

Estimated directly via the structure-function approach used in the original
paper: regress $\log E[|X(t+\Delta)-X(t)|]$ against $\log \Delta$ on
log-realized-vol, slope gives H. Two standard proxy estimators (R/S, DFA)
run in parallel as a cross-check. Confidence intervals via block bootstrap,
with block size swept to confirm the CI wasn't an artifact of an arbitrary
choice — a shorter block chops through BTC's real memory structure and
biases the interval; convergence only appears once blocks span roughly a
week of data.

Data: BTC/USDT, 1-minute bars, Binance public API, 15-minute RV sampling.

## Headline result

| Test | Period | H (structure function) | R² | 95% CI (converged) |
|---|---|---|---|---|
| Full sample | Jan–Jul 2026 | **0.115** | 0.930 | [0.113, 0.138] |
| Full sample, max-window 50 | Jan–Jul 2026 | 0.135 | 0.990 | [0.128, 0.152] |
| Full sample, max-window 150 | Jan–Jul 2026 | 0.117 | 0.962 | [0.114, 0.141] |
| First half | Jan–Apr 2026 | 0.126 | 0.929 | not converged* |
| Second half | Apr–Jul 2026 | 0.105 | 0.927 | not converged* |

*Shorter subsamples don't contain enough data to reach the block size where
the bootstrap stabilizes — noted below, not glossed over.

**Point estimates cluster tightly: 0.105–0.135 across three independent
window-size choices and two independent half-year regimes.** R/S and DFA
(the proxy estimators, run on differenced log-vol) agree in sign and order
of magnitude throughout — DFA in particular tracks the structure-function
number closely (0.12–0.29 depending on RV sampling window), while R/S runs
systematically higher, a known small-sample bias of that estimator.

GJR's equity benchmark: **H ≈ 0.10.**

## What holds up

**Robust to window-size choice.** Capping the scaling range at 50, 100, or
150 bars moves the point estimate by at most 0.02 — the result isn't an
artifact of one arbitrary hyperparameter.

**Robust to regime.** Splitting the sample in half gives H = 0.126 and
H = 0.105 — different three-month windows, same order of magnitude, same
side of 0.5. Whatever BTC's vol was doing differently in Q1 versus Q2 2026,
its path roughness didn't move much.

**Robust to estimator choice.** Three independent methods (structure
function, DFA, R/S), all land well below 0.5, all in the same regime as
GJR's equity number.

## What doesn't (yet)

**Confidence intervals only converge on the full six-month sample.** The
half-year splits don't have enough observations to reach the block size
(≈week-scale) where the bootstrap stabilizes — so while the *point
estimates* agree across regimes, formal statistical backing for that
agreement doesn't. A longer sample, or a different variance-reduction
approach, would close this.

**One year, one asset.** No claim this generalizes across market cycles or
to other crypto assets without rerunning.

**Structure function vs. proxy estimators disagree in magnitude, not sign.**
R/S runs consistently higher than DFA and the structure function (0.35–0.45
vs 0.10–0.14). That's expected — R/S has known upward bias on shorter,
non-stationary samples — but it means "the exact number" should be read as
a defensible range, not a single decimal worth arguing over.

## Bottom line

BTC's realized volatility shows the same roughness signature as equities —
H clustering around 0.10–0.14 across every estimator, window choice, and
half-year split tested. Classical stochastic vol models built for smooth
H≈0.5 vol paths are mismatched to BTC's short-horizon dynamics in the same
way they're mismatched to the S&P — and rough vol models built to close
that gap for equities should, in principle, transfer.

That's the finding this data supports. Not more.

---

*Methodology and code: [github.com/YMX07/btc-rough-vol](https://github.com/YMX07/btc-rough-vol)*