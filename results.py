"""
Run this on real BTC data (after fetch_klines_range) to produce the
three artifacts worth posting:

  1. results/scaling_plot.png   — log-log R/S & DFA fit (the actual proof)
  2. results/robustness.csv     — H across 5min/15min/1h RV sampling
  3. printed summary            — BTC H vs GJR(2018) equity benchmark

Usage:
    python results.py --start 2026-01-01 --end 2026-06-01
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data import fetch_klines_range
from src.realized_vol import log_returns, realized_volatility, log_vol_series
from src.hurst import hurst_rs, hurst_dfa

EQUITY_BENCHMARK_H = 0.10  # Gatheral, Jaisson, Rosenbaum (2018), S&P 500 RV


def scaling_plot(diag_rs: dict, diag_dfa: dict, h_rs: float, h_dfa: float, outpath: str):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, diag, h, label, ylab in [
        (axes[0], diag_rs, h_rs, "R/S", "log(R/S)"),
        (axes[1], diag_dfa, h_dfa, "DFA", "log(F(n))"),
    ]:
        key = "rs_means" if "rs_means" in diag else "fluct"
        w = diag["windows"]
        y = diag[key]
        valid = ~np.isnan(y) & (y > 0)
        log_w, log_y = np.log(w[valid]), np.log(y[valid])
        ax.scatter(log_w, log_y, s=18, color="black", zorder=3)
        fit = np.polyval(np.polyfit(log_w, log_y, 1), log_w)
        ax.plot(log_w, fit, color="crimson", lw=1.5,
                 label=f"H = {h:.3f}  (R² = {diag.get('r2', float('nan')):.3f})")
        ax.set_xlabel("log(window)")
        ax.set_ylabel(ylab)
        ax.set_title(f"{label} estimator — BTC realized vol")
        ax.legend(frameon=False)

    fig.suptitle("BTC Realized Volatility: Hurst Scaling", fontsize=13)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"saved {outpath}")


def main(start: str, end: str):
    os.makedirs("results", exist_ok=True)

    df = fetch_klines_range("BTCUSDT", "1m", start, end)
    rets = log_returns(df["close"])

    # --- robustness across sampling windows ---
    rows = []
    windows_to_test = ["5min", "15min", "1h"]
    for w in windows_to_test:
        rv = realized_volatility(rets, window=w)
        lv = log_vol_series(rv)
        # cap max_window so the fit stays on minutes-to-~1-day scales
        # (GJR measure local roughness, not macro vol-regime trend)
        max_w = min(len(lv) // 4, 100)
        h_rs, d_rs = hurst_rs(lv, min_window=4, max_window=max_w)
        h_dfa, d_dfa = hurst_dfa(lv, min_window=4, max_window=max_w)
        rows.append({"rv_window": w, "n_obs": len(lv),
                      "H_rs": round(h_rs, 3), "r2_rs": round(d_rs.get("r2", np.nan), 3),
                      "H_dfa": round(h_dfa, 3), "r2_dfa": round(d_dfa.get("r2", np.nan), 3)})
        if w == "15min":  # use this one for the headline scaling plot
            main_diag_rs, main_h_rs = d_rs, h_rs
            main_diag_dfa, main_h_dfa = d_dfa, h_dfa

    robustness = pd.DataFrame(rows)
    robustness.to_csv("results/robustness.csv", index=False)
    print(robustness.to_string(index=False))
    print()
    print(f"BTC H (DFA, 15min RV): {main_h_dfa:.3f}")
    print(f"Equity benchmark (GJR 2018): {EQUITY_BENCHMARK_H}")
    print(f"Delta: {main_h_dfa - EQUITY_BENCHMARK_H:+.3f}")

    scaling_plot(main_diag_rs, main_diag_dfa, main_h_rs, main_h_dfa,
                 "results/scaling_plot.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    main(args.start, args.end)