"""
test_hypothesis.py — PRE-COMMITTED test. Written BEFORE looking at holdout.

HYPOTHESIS (committed 2026-05-30, before touching holdout):
  The SPY-TLT rolling correlation becomes LESS NEGATIVE (toward 0/positive)
  when inflation pressure is HIGHER.
  Mechanism: when inflation is the dominant macro worry, bad news hits stocks
  AND bonds together (positive corr); when growth is the worry, they diverge
  (negative corr).

  Specific prediction: the 2021-2022 inflation surge (in the HOLDOUT window)
  should drive the SPY-TLT correlation toward / above zero.

INFLATION PROXY: we use CPI year-over-year change. (If you later re-pull and
  T10YIE breakeven is available, swap it in — it's the cleaner market-based
  measure. CPI YoY is fine and robust for a first pass.)

DECISION RULE (committed before running):
  - PASS if, in the HOLDOUT window, higher inflation is associated with a
    higher (less negative) SPY-TLT correlation: Spearman corr > +0.20.
  - PARTIAL if the sign is right (>0) but weak.
  - FAIL if the holdout relationship is flat or wrong-signed.
  We do NOT change this rule after seeing the result.

Run:  python test_hypothesis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

DATA_DIR = "data"
OUT_DIR = "figures"
HOLDOUT_FRACTION = 0.30
CORR_WINDOW = 126   # ~6 months, same as exploration


def load():
    prices = pd.read_parquet(f"{DATA_DIR}/prices.parquet")
    macro = pd.read_parquet(f"{DATA_DIR}/macro.parquet")
    rets = prices.filter(like="_ret").copy()
    rets.columns = [c.replace("_ret", "") for c in rets.columns]
    return prices, macro, rets


def build_series(rets, macro):
    # rolling SPY-TLT correlation, daily
    sbc = rets["SPY"].rolling(CORR_WINDOW).corr(rets["TLT"])
    sbc.name = "spy_tlt_corr"

    # inflation proxy: CPI YoY. macro is daily ffilled, so 252 trading days back.
    cpi = macro["CPIAUCSL"]
    cpi_yoy = (cpi / cpi.shift(365) - 1.0) * 100  # macro index is calendar-daily
    cpi_yoy.name = "cpi_yoy"

    df = pd.concat([sbc, cpi_yoy.reindex(sbc.index).ffill()], axis=1).dropna()
    return df


def split(df):
    cut = int(len(df) * (1 - HOLDOUT_FRACTION))
    return df.iloc[:cut], df.iloc[cut:]


def report(name, d):
    # Daily rolling correlations are massively autocorrelated (126d windows
    # overlap), so a daily-frequency p-value is meaningless. Resample to
    # month-end for a near-independent sample before testing.
    dm = d.resample("ME").last().dropna()
    rho, p = spearmanr(dm["cpi_yoy"], dm["spy_tlt_corr"])
    print(f"\n[{name}]  monthly n={len(dm)} (from {len(d)} daily)")
    print(f"  date range: {d.index.min().date()} -> {d.index.max().date()}")
    print(f"  Spearman(inflation, stock-bond corr) = {rho:+.3f}  (p={p:.3g})")
    print(f"  mean SPY-TLT corr: {d['spy_tlt_corr'].mean():+.3f}")
    print(f"  fraction of days corr > 0: {(d['spy_tlt_corr'] > 0).mean():.1%}")
    return rho


def main():
    prices, macro, rets = load()
    df = build_series(rets, macro)
    explore, holdout = split(df)

    print("=" * 64)
    print("PRE-COMMITTED HYPOTHESIS TEST")
    print("Higher inflation -> less-negative SPY-TLT correlation")
    print("=" * 64)

    # 1. baseline (explore window — expected to look supportive, not a real test)
    report("EXPLORE window (baseline, not the test)", explore)

    # 2. THE REAL TEST (holdout — never seen during exploration)
    rho_holdout = report("HOLDOUT window (THE TEST)", holdout)

    # 3. specific prediction: did corr go positive during 2021-22 inflation surge?
    surge = holdout[(holdout.index >= "2021-06-01") & (holdout.index <= "2023-06-01")]
    if len(surge):
        print(f"\n[2021-22 inflation surge specific check]")
        print(f"  max SPY-TLT corr in window: {surge['spy_tlt_corr'].max():+.3f}")
        print(f"  fraction of days corr > 0:  {(surge['spy_tlt_corr'] > 0).mean():.1%}")
        print(f"  peak CPI YoY in window:     {surge['cpi_yoy'].max():.1f}%")

    # committed decision rule
    print("\n" + "=" * 64)
    if rho_holdout > 0.20:
        print(f"RESULT: PASS  (holdout Spearman {rho_holdout:+.3f} > +0.20)")
    elif rho_holdout > 0:
        print(f"RESULT: PARTIAL  (right sign, weak: {rho_holdout:+.3f})")
    else:
        print(f"RESULT: FAIL  (wrong sign or flat: {rho_holdout:+.3f})")
    print("=" * 64)

    # visual: holdout, both series
    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax1.plot(holdout.index, holdout["spy_tlt_corr"], color="tab:blue", label="SPY-TLT corr (126d)")
    ax1.axhline(0, color="k", lw=0.6)
    ax1.set_ylabel("SPY-TLT rolling correlation", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(holdout.index, holdout["cpi_yoy"], color="tab:red", alpha=0.7, label="CPI YoY %")
    ax2.set_ylabel("CPI YoY %", color="tab:red")
    ax1.set_title("HOLDOUT: stock-bond correlation vs inflation")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/06_holdout_test.png", dpi=130); plt.close()
    print(f"\nFigure saved: {OUT_DIR}/06_holdout_test.png")


if __name__ == "__main__":
    main()
