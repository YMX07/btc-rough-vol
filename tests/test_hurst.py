import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.hurst import hurst_rs, hurst_dfa


def test_brownian_motion_h_near_half():
    """A pure random walk should give H ≈ 0.5 under both estimators."""
    np.random.seed(0)
    series = np.random.randn(20_000)
    h_rs, _ = hurst_rs(series)
    h_dfa, _ = hurst_dfa(series)
    assert 0.35 < h_rs < 0.65
    assert 0.35 < h_dfa < 0.65


def test_persistent_series_h_above_half():
    """Cumulative sum of a random walk (integrated noise) should read H > 0.5."""
    np.random.seed(1)
    series = np.cumsum(np.random.randn(20_000)) * 0.001
    h_dfa, _ = hurst_dfa(series)
    assert h_dfa > 0.5


def test_short_series_returns_nan_gracefully():
    h, diag = hurst_rs(np.random.randn(5))
    assert np.isnan(h)


if __name__ == "__main__":
    test_brownian_motion_h_near_half()
    test_persistent_series_h_above_half()
    test_short_series_returns_nan_gracefully()
    print("all tests passed")
