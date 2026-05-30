"""
explore.py — Phase 1: unconstrained exploration to FIND QUESTIONS (not answers).

Generates a set of views designed to surface "huh, that's weird" moments:
  1. Cross-asset correlation heatmap (how assets cluster by behavior)
  2. Asset clustering (dendrogram) — which things actually move together
  3. Rolling correlations — relationships that DRIFT or FLIP over time
  4. Regime coloring — overlay VIX-based vol regimes on returns
  5. Macro lead-lag scan — correlate macro CHANGES vs FUTURE asset returns
                            (this is a HYPOTHESIS GENERATOR, not a result — see note)

IMPORTANT DISCIPLINE (read this):
  Everything here is EXPLORATORY. With ~40 series you will find many
  "significant"-looking relationships BY CHANCE. Do NOT treat anything you
  see here as a finding. The job of this script is to make you curious about
  ONE specific thing. Then you write it down as a hypothesis, and test it on
  data you did NOT look at here (see holdout note at bottom).

Run:  python explore.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

DATA_DIR = "data"
OUT_DIR = "figures"

# Split the timeline: explore on the FIRST ~70%, reserve the rest untouched.
HOLDOUT_FRACTION = 0.30


def load():
    prices = pd.read_parquet(f"{DATA_DIR}/prices.parquet")
    macro = pd.read_parquet(f"{DATA_DIR}/macro.parquet")
    rets = prices.filter(like="_ret").copy()
    rets.columns = [c.replace("_ret", "") for c in rets.columns]
    rets = rets.dropna(how="all")
    return prices, macro, rets


def split_explore_holdout(df):
    cut = int(len(df) * (1 - HOLDOUT_FRACTION))
    return df.iloc[:cut], df.iloc[cut:]


def corr_heatmap(rets_exp):
    corr = rets_exp.corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=7)
    fig.colorbar(im, label="correlation of daily returns")
    ax.set_title("Cross-asset return correlation (explore window)")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/01_corr_heatmap.png", dpi=130); plt.close()


def cluster_assets(rets_exp):
    corr = rets_exp.corr().fillna(0)
    dist = (1 - corr).to_numpy(copy=True)
    np.fill_diagonal(dist, 0)
    Z = hierarchy.linkage(squareform(dist, checks=False), method="average")
    fig, ax = plt.subplots(figsize=(11, 5))
    hierarchy.dendrogram(Z, labels=corr.columns.tolist(), ax=ax, leaf_rotation=90)
    ax.set_title("Asset clustering by return behavior — what ACTUALLY moves together?")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/02_asset_clusters.png", dpi=130); plt.close()


def rolling_corr(rets_exp, a="SPY", b="TLT", window=126):
    if a not in rets_exp or b not in rets_exp:
        return
    rc = rets_exp[a].rolling(window).corr(rets_exp[b])
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(rc.index, rc.values)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title(f"Rolling {window}d correlation: {a} vs {b} — does it FLIP across regimes?")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/03_rolling_corr_{a}_{b}.png", dpi=130); plt.close()


def vol_regimes(prices, rets_exp):
    if "^VIX" not in prices:
        return
    vix = prices["^VIX"].reindex(rets_exp.index).ffill()
    hi = vix > vix.quantile(0.80)
    if "SPY" not in rets_exp:
        return
    cum = (1 + rets_exp["SPY"].fillna(0)).cumprod()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(cum.index, cum.values, lw=0.8)
    ax.fill_between(cum.index, cum.min(), cum.max(), where=hi.values,
                    alpha=0.2, color="red", label="high-vol regime (top 20% VIX)")
    ax.legend(); ax.set_title("SPY with high-volatility regimes shaded")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/04_vol_regimes.png", dpi=130); plt.close()


def macro_leadlag_scan(macro, rets_exp, horizon=21):
    """HYPOTHESIS GENERATOR. Correlate monthly macro CHANGES against the
    asset's return over the FOLLOWING `horizon` days. Many bars will look
    big by chance — pick ONE that's both large AND makes economic sense,
    then go test it on the holdout."""
    macro_m = macro.reindex(rets_exp.index).ffill()
    macro_chg = macro_m.diff(21)  # ~monthly change
    fwd = rets_exp.rolling(horizon).sum().shift(-horizon)  # forward return
    rows = []
    for mcol in macro_chg.columns:
        for acol in ["SPY", "TLT", "GLD", "HYG", "XLF", "XLE"]:
            if acol not in fwd:
                continue
            s = pd.concat([macro_chg[mcol], fwd[acol]], axis=1).dropna()
            if len(s) > 250:
                rows.append((mcol, acol, s.iloc[:, 0].corr(s.iloc[:, 1]), len(s)))
    scan = pd.DataFrame(rows, columns=["macro_change", "future_asset_ret", "corr", "n"])
    scan["abs"] = scan["corr"].abs()
    scan = scan.sort_values("abs", ascending=False)
    scan.to_csv(f"{OUT_DIR}/05_leadlag_scan.csv", index=False)
    print("\nTop lead-lag candidates (HYPOTHESES, not findings):")
    print(scan.head(12).to_string(index=False))
    print("\n^ These are starting points for curiosity, NOT results.")


def main():
    import os
    os.makedirs(OUT_DIR, exist_ok=True)
    prices, macro, rets = load()

    rets_exp, rets_hold = split_explore_holdout(rets)
    print(f"Explore window: {rets_exp.index.min().date()} -> {rets_exp.index.max().date()}")
    print(f"HOLDOUT (do not peek): {rets_hold.index.min().date()} -> {rets_hold.index.max().date()}")

    corr_heatmap(rets_exp)
    cluster_assets(rets_exp)
    rolling_corr(rets_exp, "SPY", "TLT")
    rolling_corr(rets_exp, "SPY", "GLD")
    vol_regimes(prices, rets_exp)
    macro_leadlag_scan(macro, rets_exp)

    print(f"\nFigures saved to ./{OUT_DIR}/")
    print("\nNEXT: pick ONE thing that surprised you. Write it as a specific")
    print("hypothesis. Then test it ONLY on the holdout window above.")


if __name__ == "__main__":
    main()
