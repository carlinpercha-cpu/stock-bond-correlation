"""
reconcile_stance.py — Does the consensus reproduce when stance is measured
the LITERATURE'S way (levels), instead of my change/direction way?

CONTEXT:
  My earlier finding (stance = 6mo CHANGE in fed funds) gave the OPPOSITE sign
  to the published consensus. A lit review showed nobody defines stance by the
  change/direction of the rate. They use LEVELS or a Taylor-rule reaction fn:
    - Yang et al. / Molenaar et al.: LEVEL of the (real) short rate
    - Baele & Van Holle: Taylor-rule reaction function (restrictive = beta>1,
      i.e. real rate driven ABOVE neutral)

  LITERATURE'S PREDICTION (what we're checking we can reproduce):
    restrictive (high real rate / above Taylor) -> POSITIVE / less-negative corr
    accommodative (low/negative real rate / below Taylor) -> NEGATIVE corr

  If level-based stance reproduces this, my pipeline is validated and the earlier
  reversal was purely a definitional artifact (change vs level). If it STILL
  disagrees, that's a candidate post-2021 finding worth pursuing.

TWO STANCE MEASURES TESTED:
  A) real_rate = FEDFUNDS - CPI YoY        (restrictive = high)
  B) taylor_gap = FEDFUNDS - taylor_rate    (restrictive = positive)
     taylor_rate = r* + infl + 0.5*(infl - target) + 0.5*(output_gap)
     using r*=0.5, target=2, output_gap proxied by NEGATIVE unemployment gap
     (unemployment gap = UNRATE - its trailing 5y average; tighter labor = +gap)

Run:  python reconcile_stance.py
"""

import pandas as pd
import numpy as np
from scipy.stats import spearmanr

DATA_DIR = "data"
CORR_WINDOW = 126
R_STAR = 0.5
INFL_TARGET = 2.0


def load():
    prices = pd.read_parquet(f"{DATA_DIR}/prices.parquet")
    macro = pd.read_parquet(f"{DATA_DIR}/macro.parquet")
    rets = prices.filter(like="_ret").copy()
    rets.columns = [c.replace("_ret", "") for c in rets.columns]

    sbc = rets["SPY"].rolling(CORR_WINDOW).corr(rets["TLT"]); sbc.name = "corr"
    cpi = macro["CPIAUCSL"]
    yoy = (cpi / cpi.shift(365) - 1.0) * 100
    ff = macro["FEDFUNDS"]
    unrate = macro["UNRATE"]

    # output-gap proxy: negative of unemployment gap (UNRATE minus its 5y avg)
    un_avg = unrate.rolling(365 * 5, min_periods=365).mean()
    output_gap = -(unrate - un_avg)  # tighter labor mkt -> positive gap

    real_rate = ff - yoy
    taylor_rate = R_STAR + yoy + 0.5 * (yoy - INFL_TARGET) + 0.5 * output_gap
    taylor_gap = ff - taylor_rate

    df = pd.concat([
        sbc,
        yoy.reindex(sbc.index).ffill().rename("yoy"),
        real_rate.reindex(sbc.index).ffill().rename("real_rate"),
        taylor_gap.reindex(sbc.index).ffill().rename("taylor_gap"),
    ], axis=1).dropna()
    print(f"Full history: {df.index.min().date()} -> {df.index.max().date()}")
    print(f"n daily = {len(df)}\n")
    return df


def test_measure(df, col, restrictive_high=True):
    # monthly sample to reduce autocorrelation
    dm = df.resample("ME").last().dropna()
    # split into restrictive vs accommodative by median of the measure
    med = dm[col].median()
    if restrictive_high:
        restrictive = dm[dm[col] > med]["corr"]
        accommodative = dm[dm[col] <= med]["corr"]
    else:
        restrictive = dm[dm[col] < med]["corr"]
        accommodative = dm[dm[col] >= med]["corr"]

    rho, p = spearmanr(dm[col], dm["corr"])
    print(f"  Stance measure: {col}  (median split at {med:+.2f})")
    print(f"    RESTRICTIVE periods:   mean corr = {restrictive.mean():+.3f}  (n={len(restrictive)})")
    print(f"    ACCOMMODATIVE periods: mean corr = {accommodative.mean():+.3f}  (n={len(accommodative)})")
    print(f"    gap (restrictive - accommodative): {restrictive.mean() - accommodative.mean():+.3f}")
    print(f"    Spearman({col}, corr) = {rho:+.3f}  (p={p:.3g})")
    # literature predicts restrictive MORE POSITIVE => gap > 0 and Spearman > 0
    consensus_sign = "+ (matches consensus)" if (restrictive.mean() - accommodative.mean()) > 0 else "- (OPPOSITE consensus)"
    print(f"    --> direction vs literature: {consensus_sign}\n")
    return rho


def main():
    df = load()
    print("LITERATURE PREDICTS: restrictive stance -> MORE POSITIVE correlation.")
    print("Checking whether level-based stance measures reproduce that.\n")
    print("-" * 64)
    print("Measure A: real short rate level (FEDFUNDS - CPI YoY)")
    test_measure(df, "real_rate", restrictive_high=True)
    print("-" * 64)
    print("Measure B: Taylor-rule gap (actual - prescribed fed funds)")
    test_measure(df, "taylor_gap", restrictive_high=True)
    print("-" * 64)
    print("INTERPRETATION:")
    print("  If both gaps are POSITIVE / Spearman positive -> pipeline reproduces")
    print("  the consensus; earlier reversal was a change-vs-level artifact.")
    print("  If still negative -> candidate post-2021 finding, investigate further.")


if __name__ == "__main__":
    main()
