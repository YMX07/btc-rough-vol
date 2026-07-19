"""
Run this on real BTC data (after fetch_klines_range) to produce the
artifacts worth posting:

  1. results/scaling_plot.png    — log-log R/S & DFA fit (increments)
  2. results/robustness.csv      — H across 5min/15min/1h RV sampling
  3. printed summary             — structure-function H with 95% bootstrap CI,
                                    vs GJR(2018) equity benchmark

Usage:
    python results.py --start 2026-01-01 --end 2026-06-01
    python results.py --start 2026-01-01 --end 2026-06-01 --max-window 50
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data import fetch_klines_range
from src.realized_vol import log_returns, realized_volatility, log_vol_series
from src.hurst import (hurst_rs, hurst_dfa, hurst_structure_function,
                        hurst_structure_function_bootstrap)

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
        ax.set_title(f"{label} estimator — BTC log-vol increments")
        ax.legend(frameon=False)

    fig.suptitle("BTC Realized Volatility: Hurst Scaling", fontsize=13)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"saved {outpath}")


def bootstrap_hist(boot_hs: np.ndarray, h_point: float, ci: tuple, outpath: str):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(boot_hs, bins=40, color="steelblue", alpha=0.8)
    ax.axvline(h_point, color="crimson", lw=2, label=f"point estimate H={h_point:.3f}")
    ax.axvline(ci[0], color="black", ls="--", lw=1)
    ax.axvline(ci[1], color="black", ls="--", lw=1,
               label=f"95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
    ax.axvline(EQUITY_BENCHMARK_H, color="green", ls=":", lw=2,
               label=f"GJR equity benchmark H={EQUITY_BENCHMARK_H}")
    ax.set_xlabel("H (block-bootstrap replicates)")
    ax.set_title("Structure-function H — block bootstrap distribution")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"saved {outpath}")


def main(start: str, end: str, max_window: int):
    os.makedirs("results", exist_ok=True)

    df = fetch_klines_range("BTCUSDT", "1m", start, end)
    rets = log_returns(df["close"])

    # --- robustness across sampling windows (R/S & DFA on increments) ---
    rows = []
    windows_to_test = ["5min", "15min", "1h"]
    for w in windows_to_test:
        rv = realized_volatility(rets, window=w)
        lv = log_vol_series(rv)
        d_lv = np.diff(lv)  # R/S and DFA expect increments, not levels
        max_w = min(len(d_lv) // 4, max_window)
        h_rs, d_rs = hurst_rs(d_lv, min_window=4, max_window=max_w)
        h_dfa, d_dfa = hurst_dfa(d_lv, min_window=4, max_window=max_w)
        rows.append({"rv_window": w, "n_obs": len(lv),
                      "H_rs": round(h_rs, 3), "r2_rs": round(d_rs.get("r2", np.nan), 3),
                      "H_dfa": round(h_dfa, 3), "r2_dfa": round(d_dfa.get("r2", np.nan), 3)})
        if w == "15min":  # use this one for the headline scaling plot
            main_diag_rs, main_h_rs = d_rs, h_rs
            main_diag_dfa, main_h_dfa = d_dfa, h_dfa
            main_lv = lv  # keep the LEVEL series (not diffed) for structure function

    robustness = pd.DataFrame(rows)
    robustness.to_csv("results/robustness.csv", index=False)
    print("--- R/S & DFA (proxy estimators, on increments) ---")
    print(robustness.to_string(index=False))
    print()

    scaling_plot(main_diag_rs, main_diag_dfa, main_h_rs, main_h_dfa,
                 "results/scaling_plot.png")

    # --- structure-function estimator (direct GJR replication, on level) ---
    print()
    print("--- Structure-function H (GJR direct method, 15min RV) ---")
    h_sf, diag_sf = hurst_structure_function(main_lv, min_lag=1, max_lag=max_window)
    print(f"Point estimate: H = {h_sf:.3f}  (R² = {diag_sf['r2']:.3f})")

    h_pt, ci, boot_hs = hurst_structure_function_bootstrap(
        main_lv, n_boot=500, block_size=max(20, len(main_lv) // 100),
        min_lag=1, max_lag=max_window)
    print(f"Block-bootstrap 95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]  (n_boot={len(boot_hs)})")
    print(f"Equity benchmark (GJR 2018): {EQUITY_BENCHMARK_H}")
    in_ci = ci[0] <= EQUITY_BENCHMARK_H <= ci[1]
    print(f"Equity benchmark falls {'INSIDE' if in_ci else 'OUTSIDE'} the 95% CI")

    bootstrap_hist(boot_hs, h_pt, ci, "results/bootstrap_ci.png")

    with open("results/summary.txt", "w") as f:
        f.write(f"Period: {start} to {end}\n")
        f.write(f"Structure-function H: {h_pt:.3f}\n")
        f.write(f"95% bootstrap CI: [{ci[0]:.3f}, {ci[1]:.3f}]\n")
        f.write(f"Equity benchmark (GJR 2018): {EQUITY_BENCHMARK_H}\n")
        f.write(f"Benchmark inside CI: {in_ci}\n")
        f.write(f"R/S & DFA robustness table:\n{robustness.to_string(index=False)}\n")
    print("saved results/summary.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--max-window", type=int, default=100,
                         help="cap on scaling window/lag (bars) — rerun with "
                              "different values (e.g. 50, 100, 150) to test sensitivity")
    args = parser.parse_args()
    main(args.start, args.end, args.max_window)