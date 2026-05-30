"""
regime_dependence.py — DESCRIPTIVE / EXPLORATORY (full history). NOT a blind test.

HONESTY LABEL: the regime-dependence idea arose from comparing explore vs
holdout results, so there is no untouched data left to confirm it. Everything
below is DESCRIPTION of patterns in already-seen data, meant to GENERATE a
hypothesis for future out-of-sample testing — not to confirm one now. Report
it that way.

QUESTION:
  We found the inflation->(stock-bond correlation) relationship REVERSED sign
  between 2008-2021 (rising inflation -> less negative corr) and 2021-2026
  (rising inflation -> more negative corr). What distinguishes those regimes?

  Leading candidate: MONETARY POLICY STANCE. When the Fed is HIKING, inflation
  news = tightening news that hits stocks AND bonds together (positive corr).
  When the Fed is on hold / easing, growth surprises move them oppositely.

APPROACH (purely descriptive):
  Classify each day by Fed stance (fed funds rising vs flat/falling, 6mo change).
  Within each stance, look at the relationship between inflation acceleration
  and the SPY-TLT correlation. Does the SIGN of that relationship flip by stance?

Run:  python regime_dependence.py
"""

import pandas as pd
import numpy as np
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

DATA_DIR = "data"
OUT_DIR = "figures"
CORR_WINDOW = 126


def load_full():
    prices = pd.read_parquet(f"{DATA_DIR}/prices.parquet")
    macro = pd.read_parquet(f"{DATA_DIR}/macro.parquet")
    rets = prices.filter(like="_ret").copy()
    rets.columns = [c.replace("_ret", "") for c in rets.columns]

    sbc = rets["SPY"].rolling(CORR_WINDOW).corr(rets["TLT"]); sbc.name = "corr"
    cpi = macro["CPIAUCSL"]
    yoy = (cpi / cpi.shift(365) - 1.0) * 100
    accel = yoy.diff(90)
    ff = macro["FEDFUNDS"]
    ff_chg = ff.diff(180)  # 6-month change in fed funds rate

    df = pd.concat([
        sbc,
        yoy.reindex(sbc.index).ffill().rename("yoy"),
        accel.reindex(sbc.index).ffill().rename("accel"),
        ff.reindex(sbc.index).ffill().rename("fedfunds"),
        ff_chg.reindex(sbc.index).ffill().rename("ff_chg"),
    ], axis=1).dropna()
    print(f"Full history: {df.index.min().date()} -> {df.index.max().date()}\n")
    return df


def describe_by_stance(df):
    hiking = df[df["ff_chg"] > 0.25]    # fed funds up >0.25pt over 6mo
    holding = df[df["ff_chg"].abs() <= 0.25]
    cutting = df[df["ff_chg"] < -0.25]

    print("Mean SPY-TLT correlation by Fed stance:")
    for name, d in [("HIKING (ff +>0.25/6mo)", hiking),
                    ("HOLDING (flat)", holding),
                    ("CUTTING (ff -<0.25/6mo)", cutting)]:
        if len(d) > 30:
            rho, p = spearmanr(d["accel"], d["corr"])
            print(f"  {name:26s} n={len(d):5d}  mean corr={d['corr'].mean():+.3f}  "
                  f"frac>0={np.mean(d['corr']>0):.0%}  "
                  f"Spearman(accel,corr)={rho:+.3f}")

    print("\nKey question: does Spearman(accel, corr) FLIP SIGN between")
    print("hiking and non-hiking stances? If yes, that's the regime-dependence")
    print("story — inflation acceleration helps the hedge when the Fed is easy,")
    print("hurts it when the Fed is hiking.\n")
    return hiking, holding, cutting


def plot(df):
    fig, ax = plt.subplots(figsize=(11, 6))
    sc = ax.scatter(df["accel"], df["corr"], c=df["ff_chg"], cmap="coolwarm",
                    s=8, alpha=0.6, vmin=-2, vmax=2)
    ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("inflation acceleration (3mo change in CPI YoY)")
    ax.set_ylabel("SPY-TLT correlation")
    fig.colorbar(sc, label="Fed funds 6mo change (red=hiking)")
    ax.set_title("Does Fed stance (color) govern the accel->corr relationship?")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/09_regime_dependence.png", dpi=130); plt.close()
    print("Figure saved: figures/09_regime_dependence.png")


def main():
    import os
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_full()
    describe_by_stance(df)
    plot(df)
    print("\nReminder: this is DESCRIPTIVE. Any pattern here is a hypothesis for")
    print("FUTURE out-of-sample testing, not a confirmed result.")


if __name__ == "__main__":
    main()
