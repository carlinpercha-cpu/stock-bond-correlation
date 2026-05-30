"""
test_acceleration.py — Refined hypothesis test on HOLDOUT.

NOTE ON HONESTY: this is iterative/confirmatory, NOT a pristine blind test.
The holdout figure has been viewed during hypothesis refinement. Report this
result as "out-of-sample confirmation of an iteratively-refined hypothesis,"
not as a first-look blind test. That's still legitimate — just labeled honestly.

REFINED HYPOTHESIS (committed before running this script):
  The SPY-TLT correlation rises toward/above zero when inflation is
  ACCELERATING (3-month change in CPI YoY high), regardless of inflation LEVEL.

  Discriminating prediction: in the holdout, the RISING-inflation regime should
  show a markedly higher (less negative / positive) SPY-TLT correlation than the
  FALLING-inflation regime -- EVEN when restricting to periods of comparably
  ELEVATED inflation level. This is what separates the acceleration story from
  the level story: the level hypothesis predicts no difference between two
  equally-high-inflation periods; the acceleration hypothesis predicts a big one.

DECISION RULE (committed before running):
  PASS    if mean corr(rising) - mean corr(falling) > +0.15 AND the elevated-only
          contrast (high level, rising vs falling) is also > +0.10.
  PARTIAL if the full-sample contrast is > +0.15 but the elevated-only contrast
          washes out (then level and acceleration are confounded, can't separate).
  FAIL    if rising-vs-falling shows no meaningful difference.
  Not changed after seeing the result.

Run:  python test_acceleration.py
"""

import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt

DATA_DIR = "data"
OUT_DIR = "figures"
HOLDOUT_FRACTION = 0.30
CORR_WINDOW = 126
ACCEL_THRESHOLD = 1.5     # committed: "rising" = 3mo change in CPI YoY > 1.5 pts
ELEVATED_LEVEL = 3.0      # committed: "elevated" = CPI YoY > 3% (for the clean contrast)


def load_holdout():
    prices = pd.read_parquet(f"{DATA_DIR}/prices.parquet")
    macro = pd.read_parquet(f"{DATA_DIR}/macro.parquet")
    rets = prices.filter(like="_ret").copy()
    rets.columns = [c.replace("_ret", "") for c in rets.columns]

    sbc = rets["SPY"].rolling(CORR_WINDOW).corr(rets["TLT"]); sbc.name = "corr"
    cpi = macro["CPIAUCSL"]
    yoy = (cpi / cpi.shift(365) - 1.0) * 100
    accel = yoy.diff(90)
    df = pd.concat([sbc,
                    yoy.reindex(sbc.index).ffill().rename("yoy"),
                    accel.reindex(sbc.index).ffill().rename("accel")], axis=1).dropna()
    cut = int(len(df) * (1 - HOLDOUT_FRACTION))
    hold = df.iloc[cut:]
    print(f"HOLDOUT: {hold.index.min().date()} -> {hold.index.max().date()}\n")
    return hold


def summarize(label, s):
    print(f"  {label:30s} n={len(s):5d}  mean corr={s.mean():+.3f}  "
          f"frac>0={np.mean(s>0):.0%}")


def main():
    import os
    os.makedirs(OUT_DIR, exist_ok=True)
    h = load_holdout()

    rising = h[h["accel"] > ACCEL_THRESHOLD]["corr"]
    falling = h[h["accel"] <= ACCEL_THRESHOLD]["corr"]

    if len(rising) < 20:
        print(f"WARNING: only {len(rising)} days above accel threshold "
              f"{ACCEL_THRESHOLD}. Holdout may not contain a strong surge at "
              f"this cutoff. Max accel seen: {h['accel'].max():.2f}. "
              f"Consider lowering ACCEL_THRESHOLD to ~{h['accel'].quantile(0.85):.2f}.\n")

    print("Full holdout — acceleration split:")
    summarize("RISING inflation (accel>1.5)", rising)
    summarize("FALLING/stable (accel<=1.5)", falling)
    full_gap = rising.mean() - falling.mean()
    print(f"  --> gap (rising - falling): {full_gap:+.3f}")
    if len(rising) > 20 and len(falling) > 20:
        u, p = mannwhitneyu(rising, falling, alternative="greater")
        print(f"  --> Mann-Whitney p (rising>falling): {p:.3g}")

    # THE DISCRIMINATING TEST: restrict to ELEVATED level, then split by accel.
    # If level were the driver, these two should look the SAME.
    elev = h[h["yoy"] > ELEVATED_LEVEL]
    e_rise = elev[elev["accel"] > ACCEL_THRESHOLD]["corr"]
    e_fall = elev[elev["accel"] <= ACCEL_THRESHOLD]["corr"]
    print(f"\nElevated-inflation ONLY (CPI YoY > {ELEVATED_LEVEL}%) — the clean contrast:")
    summarize("  elevated & RISING", e_rise)
    summarize("  elevated & FALLING", e_fall)
    elev_gap = (e_rise.mean() - e_fall.mean()) if len(e_rise) and len(e_fall) else np.nan
    print(f"  --> gap within elevated: {elev_gap:+.3f}")

    print("\n" + "=" * 64)
    if full_gap > 0.15 and pd.notna(elev_gap) and elev_gap > 0.10:
        print(f"RESULT: PASS — acceleration drives corr, separable from level.")
        print(f"  full gap {full_gap:+.3f}, elevated-only gap {elev_gap:+.3f}")
    elif full_gap > 0.15:
        print(f"RESULT: PARTIAL — rising>falling overall ({full_gap:+.3f}), but")
        print(f"  level & acceleration are confounded (elevated-only gap {elev_gap:+.3f}).")
    else:
        print(f"RESULT: FAIL — no meaningful rising-vs-falling difference ({full_gap:+.3f}).")
    print("=" * 64)

    # scatter: accel vs corr, colored by level
    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(h["accel"], h["corr"], c=h["yoy"], cmap="plasma", s=8, alpha=0.6)
    ax.axvline(ACCEL_THRESHOLD, color="k", ls="--", lw=0.8, label=f"accel={ACCEL_THRESHOLD}")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("inflation acceleration (3mo change in CPI YoY, pts)")
    ax.set_ylabel("SPY-TLT correlation")
    fig.colorbar(sc, label="CPI YoY level %")
    ax.legend(); ax.set_title("HOLDOUT: does acceleration (x) beat level (color)?")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/08_acceleration_test.png", dpi=130); plt.close()
    print("\nFigure saved: figures/08_acceleration_test.png")


if __name__ == "__main__":
    main()
