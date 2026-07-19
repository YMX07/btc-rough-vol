"""
Hurst exponent estimation for BTC log-price / volatility series.

Two estimators, cross-validated against each other:
  1. Rescaled Range (R/S) — classic, sensitive to short samples
  2. DFA (Detrended Fluctuation Analysis) — robust to non-stationarity

Reference: Gatheral, Jaisson, Rosenbaum (2018), "Volatility is Rough" —
realized vol time series typically show H ≈ 0.1, far below the
H = 0.5 (Brownian) benchmark. This module lets you check that on BTC.
"""

from __future__ import annotations
import numpy as np


def _rs_single_scale(series: np.ndarray, window: int) -> float:
    n_chunks = len(series) // window
    if n_chunks == 0:
        return np.nan
    rs_vals = []
    for i in range(n_chunks):
        chunk = series[i * window:(i + 1) * window]
        mean = chunk.mean()
        dev = np.cumsum(chunk - mean)
        r = dev.max() - dev.min()
        s = chunk.std(ddof=1)
        if s > 0:
            rs_vals.append(r / s)
    return np.mean(rs_vals) if rs_vals else np.nan


def hurst_rs(series: np.ndarray, min_window: int = 10, max_window: int | None = None,
             n_scales: int = 20) -> tuple[float, dict]:
    """
    R/S Hurst estimate via log-log regression of rescaled range vs window size.
    Returns (H, diagnostics).
    """
    series = np.asarray(series, dtype=float)
    n = len(series)
    max_window = max_window or n // 4
    windows = np.unique(np.logspace(np.log10(min_window), np.log10(max_window),
                                     n_scales).astype(int))
    windows = windows[windows >= min_window]

    rs_means = np.array([_rs_single_scale(series, w) for w in windows])
    valid = ~np.isnan(rs_means) & (rs_means > 0)
    log_w = np.log(windows[valid])
    log_rs = np.log(rs_means[valid])

    if log_w.size < 2:
        return np.nan, {"windows": windows, "rs_means": rs_means}

    slope, intercept = np.polyfit(log_w, log_rs, 1)
    resid = log_rs - (slope * log_w + intercept)
    r2 = 1 - np.sum(resid ** 2) / np.sum((log_rs - log_rs.mean()) ** 2)

    return slope, {"windows": windows, "rs_means": rs_means, "r2": r2}


def hurst_dfa(series: np.ndarray, min_window: int = 10, max_window: int | None = None,
              n_scales: int = 20, order: int = 1) -> tuple[float, dict]:
    """
    DFA Hurst estimate. More robust than R/S for short / non-stationary series
    (typical of realized vol on BTC, which has regime shifts).
    """
    series = np.asarray(series, dtype=float)
    n = len(series)
    max_window = max_window or n // 4
    profile = np.cumsum(series - series.mean())

    windows = np.unique(np.logspace(np.log10(min_window), np.log10(max_window),
                                     n_scales).astype(int))
    windows = windows[windows >= (order + 2)]

    fluct = []
    valid_windows = []
    for w in windows:
        n_chunks = n // w
        if n_chunks == 0:
            continue
        chunks = profile[:n_chunks * w].reshape(n_chunks, w)
        x = np.arange(w)
        f2 = []
        for c in chunks:
            coeffs = np.polyfit(x, c, order)
            trend = np.polyval(coeffs, x)
            f2.append(np.mean((c - trend) ** 2))
        fluct.append(np.sqrt(np.mean(f2)))
        valid_windows.append(w)

    valid_windows = np.array(valid_windows)
    fluct = np.array(fluct)
    mask = fluct > 0
    log_w = np.log(valid_windows[mask])
    log_f = np.log(fluct[mask])

    if log_w.size < 2:
        return np.nan, {"windows": valid_windows, "fluct": fluct}

    slope, intercept = np.polyfit(log_w, log_f, 1)
    resid = log_f - (slope * log_w + intercept)
    r2 = 1 - np.sum(resid ** 2) / np.sum((log_f - log_f.mean()) ** 2)

    return slope, {"windows": valid_windows, "fluct": fluct, "r2": r2}


def hurst_structure_function(series: np.ndarray, lags: np.ndarray | None = None,
                              q: float = 1.0, min_lag: int = 1,
                              max_lag: int | None = None,
                              n_lags: int = 20) -> tuple[float, dict]:
    """
    GJR (2018)-style estimator: regress log E[|X_{t+lag} - X_t|^q] against
    log(lag). Slope / q = H. This is the estimator actually used in
    'Volatility is Rough' — R/S and DFA are standard proxies, this is
    the direct replication.
    """
    series = np.asarray(series, dtype=float)
    n = len(series)
    max_lag = max_lag or max(min_lag + 1, n // 10)

    if lags is None:
        lags = np.unique(np.logspace(np.log10(min_lag), np.log10(max_lag), n_lags).astype(int))
        lags = lags[lags >= min_lag]

    valid_lags, moments = [], []
    for lag in lags:
        if lag >= n:
            continue
        diffs = series[lag:] - series[:-lag]
        m = np.mean(np.abs(diffs) ** q)
        if m > 0:
            valid_lags.append(lag)
            moments.append(m)

    valid_lags = np.array(valid_lags)
    moments = np.array(moments)
    if len(valid_lags) < 2:
        return np.nan, {"lags": valid_lags, "moments": moments}

    log_lag = np.log(valid_lags)
    log_m = np.log(moments)
    slope, intercept = np.polyfit(log_lag, log_m, 1)
    resid = log_m - (slope * log_lag + intercept)
    r2 = 1 - np.sum(resid ** 2) / np.sum((log_m - log_m.mean()) ** 2)
    h = slope / q

    return h, {"lags": valid_lags, "moments": moments, "r2": r2, "q": q}


def hurst_structure_function_bootstrap(series: np.ndarray, n_boot: int = 500,
                                        block_size: int = 50,
                                        **sf_kwargs) -> tuple[float, tuple[float, float], np.ndarray]:
    """
    Block-bootstrap CI for the structure-function H estimate.

    `series` should be the level series (e.g. log-vol itself), same as
    hurst_structure_function expects. Internally this resamples blocks of
    the series' INCREMENTS (stationary) rather than the level series
    itself — block-bootstrapping a non-stationary level series creates
    artificial jumps at block boundaries and biases H upward.
    Returns (point_estimate, (ci_low, ci_high), all_bootstrap_H).
    """
    series = np.asarray(series, dtype=float)
    increments = np.diff(series)
    n = len(increments)
    n_blocks = n // block_size
    if n_blocks < 2:
        raise ValueError("series too short for given block_size")

    h_point, _ = hurst_structure_function(series, **sf_kwargs)

    boot_hs = []
    rng = np.random.default_rng(42)
    for _ in range(n_boot):
        block_starts = rng.integers(0, n - block_size, size=n_blocks)
        resampled_increments = np.concatenate([increments[s:s + block_size] for s in block_starts])
        resampled_level = np.concatenate([[series[0]], series[0] + np.cumsum(resampled_increments)])
        h_b, _ = hurst_structure_function(resampled_level, **sf_kwargs)
        if not np.isnan(h_b):
            boot_hs.append(h_b)

    boot_hs = np.array(boot_hs)
    ci_low, ci_high = np.percentile(boot_hs, [2.5, 97.5])
    return h_point, (ci_low, ci_high), boot_hs
    """Quick interpretation string for a README / LinkedIn screenshot."""
    if np.isnan(h_estimate):
        return "insufficient data"
    if h_estimate < 0.2:
        return "rough (consistent with Gatheral-Jaisson-Rosenbaum, H≈0.1)"
    if h_estimate < 0.45:
        return "mildly rough / anti-persistent"
    if h_estimate <= 0.55:
        return "≈ Brownian (H≈0.5), no roughness detected"
    return "persistent / trending"