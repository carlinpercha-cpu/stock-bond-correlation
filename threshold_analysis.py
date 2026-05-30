"""
threshold_analysis.py — EXPLORE-WINDOW ONLY. Holdout stays untouched.

Question (refined after seeing the puzzle): the stock-bond correlation may
relate to inflation as a THRESHOLD/STEP rather than a smooth linear trend.
i.e. corr stays negative while inflation is "normal", and jumps toward/above
zero once inflation exceeds some level.

This script does NOT touch the holdout. It only characterizes the shape of
the relationship on 2008-2021 so we can form a crisp, pre-committed
prediction to test on the holdout LATER, once.

Three views:
  1. Binned: average SPY-TLT corr within inflation buckets (is it a step?)
  2. Threshold scan: for each candidate CPI cutoff, compare mean corr
     above vs below. Find where the gap is largest.
  3. Same, but for inflation MOMENTUM (3-month change) as an alternative driver.

Run:  python threshold_analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = "data"
OUT_DIR = "figures"
HOLDOUT_FRACTION = 0.30
CORR_WINDOW = 126


def load_explore():
    prices = pd.read_parquet(f"{DATA_DIR}/prices.parquet")
    macro = pd.read_parquet(f"{DATA_DIR}/macro.parquet")
    rets = prices.filter(like="_ret").copy()
    rets.columns = [c.replace("_ret", "") for c in rets.columns]

    sbc = rets["SPY"].rolling(CORR_WINDOW).corr(rets["TLT"])
    sbc.name = "spy_tlt_corr"
    cpi = macro["CPIAUCSL"]
    cpi_yoy = (cpi / cpi.shift(365) - 1.0) * 100
    cpi_yoy.name = "cpi_yoy"
    cpi_mom = cpi_yoy.diff(90)  # 3-month change in the YoY rate (acceleration)
    cpi_mom.name = "cpi_accel"

    df = pd.concat([sbc,
                    cpi_yoy.reindex(sbc.index).ffill(),
                    cpi_mom.reindex(sbc.index).ffill()], axis=1).dropna()

    cut = int(len(df) * (1 - HOLDOUT_FRACTION))
    explore = df.iloc[:cut]
    print(f"EXPLORE only: {explore.index.min().date()} -> {explore.index.max().date()}")
    print("(holdout untouched)\n")
    return explore


def binned(df):
    bins = [-np.inf, 1, 2, 3, 4, 5, np.inf]
    labels = ["<1%", "1-2%", "2-3%", "3-4%", "4-5%", ">5%"]
    df = df.copy()
    df["bucket"] = pd.cut(df["cpi_yoy"], bins=bins, labels=labels)
    g = df.groupby("bucket", observed=True)["spy_tlt_corr"].agg(["mean", "count"])
    print("Mean SPY-TLT correlation by inflation bucket:")
    print(g.to_string())
    print()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(g.index.astype(str), g["mean"], color="tab:purple", alpha=0.8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("CPI YoY bucket"); ax.set_ylabel("mean SPY-TLT corr")
    ax.set_title("Is it a step? Stock-bond corr by inflation level (explore window)")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/07_threshold_bins.png", dpi=130); plt.close()
    return g


def threshold_scan(df, col="cpi_yoy", lo=1.0, hi=6.0, step=0.25):
    print(f"Threshold scan on {col}: mean corr BELOW vs ABOVE each cutoff")
    rows = []
    for thr in np.arange(lo, hi + 1e-9, step):
        below = df[df[col] <= thr]["spy_tlt_corr"]
        above = df[df[col] > thr]["spy_tlt_corr"]
        if len(below) > 60 and len(above) > 60:
            rows.append((thr, below.mean(), above.mean(),
                         above.mean() - below.mean(), len(above)))
    scan = pd.DataFrame(rows, columns=["cutoff", "mean_below", "mean_above",
                                       "gap_above_minus_below", "n_above"])
    scan = scan.sort_values("gap_above_minus_below", ascending=False)
    print(scan.head(8).to_string(index=False))
    best = scan.iloc[0]
    print(f"\n  Largest step at {col} ~ {best['cutoff']:.2f}%: "
          f"corr {best['mean_below']:+.3f} below -> {best['mean_above']:+.3f} above\n")
    return scan


def main():
    import os
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_explore()
    binned(df)
    print("-" * 60)
    threshold_scan(df, "cpi_yoy")
    print("-" * 60)
    threshold_scan(df, "cpi_accel", lo=-1.0, hi=2.0, step=0.1)
    print("Figure saved: figures/07_threshold_bins.png")
    print("\nNEXT: if there's a clear step, we write ONE crisp prediction")
    print("(e.g. 'corr is positive when CPI YoY > X%') and test it on the")
    print("holdout ONCE. If no clear step, that's also an honest finding.")


if __name__ == "__main__":
    main()
