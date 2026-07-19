"""
Realized volatility measures on BTC intraday returns.
Feed these into hurst.py — roughness shows up in the *vol* series,
not the price series itself.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices).diff().dropna()


def realized_variance(returns: pd.Series, window: str = "1D") -> pd.Series:
    """Sum of squared returns, resampled to `window` buckets."""
    return (returns ** 2).resample(window).sum()


def realized_volatility(returns: pd.Series, window: str = "1D",
                         annualize_factor: float | None = None) -> pd.Series:
    rv = np.sqrt(realized_variance(returns, window))
    if annualize_factor:
        rv = rv * np.sqrt(annualize_factor)
    return rv


def bipower_variation(returns: pd.Series, window: str = "1D") -> pd.Series:
    """
    Jump-robust volatility estimator (Barndorff-Nielsen & Shephard).
    Useful on BTC where realized variance is jump-contaminated.
    """
    abs_ret = returns.abs()
    product = abs_ret * abs_ret.shift(1)
    scale = np.pi / 2
    return (scale * product).resample(window).sum().apply(np.sqrt)


def log_vol_series(rv: pd.Series, eps: float = 1e-12) -> np.ndarray:
    """Log realized vol — the series you actually feed to the Hurst estimator."""
    return np.log(rv.clip(lower=eps).dropna().values)
