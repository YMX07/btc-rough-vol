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


def rough_vol_diagnosis(h_estimate: float) -> str:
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
