# Stock–Bond Correlation: A Replication & Reconciliation Study

An exploratory time-series investigation into **what governs when the stock–bond hedge weakens or reverses** — the negative SPY–TLT correlation that underpins the classic 60/40 portfolio.

This repo is less about the answer than about the **process**: pre-committed out-of-sample tests, honestly-reported failures, and a reconciliation with the published academic literature when my results appeared to contradict it.

> **What this is:** a learning project and replication exercise. It is **not** novel research or investment advice. Nothing here is a tradable signal.

## TL;DR — the arc

1. **Predicted** the stock–bond correlation would flip positive in a held-out window (2021–2026). ✅ Confirmed out-of-sample (mean −0.40 → +0.05).
2. **Tested** inflation *level* and inflation *acceleration* as mechanisms. ❌ Both failed out-of-sample; acceleration **reversed sign**.
3. The reversal traced to how I measured **monetary-policy stance**. Measuring stance as a *change* in the policy rate gave the opposite sign to the literature; re-measuring it as a *level* (real short rate) **reproduced the consensus**.

**Headline lesson (methodological):** the sign of the policy/correlation relationship depends on whether "restrictive policy" is operationalized as a **level** or a **change**.

| Stance measure | Restrictive − Accommodative corr | Spearman(stance, corr) |
|---|---|---|
| Change-based (6mo Δ fed funds) | − (restrictive *more* negative) | opposite to consensus |
| **Level-based: real short rate** | **+0.125** (restrictive *less* negative) | **+0.27 (p≈4e-5)** |
| Level-based: Taylor-rule gap* | +0.07 | +0.08 (n.s.) |

\*Simplified Taylor rule (fixed r*, unemployment-gap proxy); directional only.

## How to run

```bash
pip install -r requirements.txt
export FRED_API_KEY=your_free_key   # https://fredaccount.stlouisfed.org/apikeys
python fetch_data.py        # builds data/prices.parquet + data/macro.parquet
python explore.py           # exploratory figures (correlation, clustering, regimes)
python test_hypothesis.py   # pre-committed holdout test: inflation level
python test_acceleration.py # pre-committed holdout test: inflation acceleration
python reconcile_stance.py  # level-vs-change reconciliation with the literature
```

## What's here

| File | Purpose |
|---|---|
| `fetch_data.py` | Pulls cross-asset prices (yfinance) + macro (FRED), handles release lags |
| `explore.py` | Exploratory views — generates *questions*, not conclusions |
| `test_hypothesis.py` | Pre-committed out-of-sample test (inflation level) |
| `test_acceleration.py` | Pre-committed out-of-sample test (inflation acceleration) |
| `reconcile_stance.py` | Re-measures policy stance the literature's way; reconciles the sign |
| `docs/` | Full write-up (research note) and figures |

## Method discipline

- Explore/holdout split fixed **before** any modeling; one reserved out-of-sample test.
- Decision rules pre-committed and never revised after seeing results.
- Failed and sign-reversed hypotheses reported, not discarded.
- An apparent contradiction with the literature was treated as a **pipeline suspect first**, then reconciled.

## Limitations

Leans on essentially one tightening episode (2022); uses TLT (~20y) where the literature uses 5y Treasuries and a 126-day window where it uses DCC-MIDAS/36-month — so the reconciliation is **directional, not like-for-like**. See `docs/` for the full discussion.

## Key references

- Baele & Van Holle (2017), *Stock-Bond Correlations, Macroeconomic Regimes and Monetary Policy*, SSRN 3075816
- Molenaar et al. (2024), *Empirical Evidence on the Stock–Bond Correlation*, Financial Analysts Journal
- Campbell, Pflueger & Viceira (2020), *Macroeconomic Drivers of Bond and Equity Risks*, JPE
- Baele, Bekaert & Inghelbrecht (2010), *The Determinants of Stock and Bond Return Comovements*, RFS

*Data: Yahoo Finance (prices), FRED (macro). Built for learning, May 2026.*
