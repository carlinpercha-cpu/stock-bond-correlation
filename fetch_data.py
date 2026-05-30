"""
fetch_data.py — Assemble a broad, multi-domain dataset for exploration.

Pulls:
  - Cross-asset price data via yfinance (equities, bonds, commodities, FX, crypto, vol)
  - Macro series via FRED (rates, inflation, employment, credit, sentiment, conditions)

Outputs two aligned daily DataFrames saved to /data:
  - prices.parquet    (asset levels + daily returns)
  - macro.parquet     (macro series, forward-filled to daily, RELEASE-LAGGED)

Run:  python fetch_data.py
Needs: pip install yfinance fredapi pandas pyarrow
FRED API key (free): https://fred.stlouisfed.org/docs/api/api_key.html
  -> put it in the FRED_API_KEY env var, or paste below.
"""

import os
import pandas as pd
import yfinance as yf

START = "2007-01-01"   # spans 2008 crisis, COVID, 2022 rate hikes -> multiple regimes
DATA_DIR = "data"

# ---- Cross-asset universe (ETF proxies keep it free + liquid) ----
ASSETS = {
    # US equity
    "SPY": "S&P 500", "QQQ": "Nasdaq 100", "IWM": "Small caps",
    # sectors (for disaggregation later)
    "XLK": "Tech", "XLF": "Financials", "XLE": "Energy",
    "XLP": "Staples", "XLU": "Utilities", "XLV": "Health",
    # bonds
    "TLT": "20Y Treasury", "IEF": "7-10Y Treasury", "HYG": "High-yield credit", "LQD": "IG credit",
    # commodities / real assets
    "GLD": "Gold", "USO": "Oil", "DBA": "Agriculture", "VNQ": "Real estate",
    # FX / international / crypto / vol
    "UUP": "US Dollar", "EEM": "Emerging mkts", "EFA": "Developed ex-US",
    "BTC-USD": "Bitcoin", "^VIX": "VIX",
}

# ---- Macro universe (FRED codes). Mix of usual + less-traveled. ----
MACRO = {
    # rates / curve
    "DGS10": "10Y yield", "DGS2": "2Y yield", "DGS3MO": "3M yield",
    "T10Y2Y": "10Y-2Y spread", "FEDFUNDS": "Fed funds",
    # inflation / money
    "CPIAUCSL": "CPI", "T10YIE": "10Y breakeven inflation", "M2SL": "M2 money supply",
    # activity / labor
    "UNRATE": "Unemployment", "ICSA": "Initial jobless claims",
    "INDPRO": "Industrial production", "HOUST": "Housing starts",
    "UMCSENT": "Consumer sentiment", "PAYEMS": "Nonfarm payrolls",
    # stress / conditions / credit (the underused stuff)
    "NFCI": "Chicago Fed financial conditions",
    "STLFSI4": "St. Louis Fed stress index",
    "BAMLH0A0HYM2": "High-yield credit spread",
    "BAA10Y": "Baa corporate spread",
}

# Approximate publication lag (days) so we only "know" macro after its release,
# not on its reference date. Crude but prevents the most common lookahead bug.
RELEASE_LAG_DAYS = {
    "CPIAUCSL": 14, "UNRATE": 7, "PAYEMS": 7, "INDPRO": 16,
    "HOUST": 18, "UMCSENT": 14, "M2SL": 25, "ICSA": 5,
}
DEFAULT_LAG = 1  # daily/market series known next day


def fetch_prices():
    print("Downloading asset prices...")
    tickers = list(ASSETS.keys())
    raw = yf.download(tickers, start=START, progress=False, auto_adjust=True)["Close"]
    raw = raw.ffill().dropna(how="all")
    rets = raw.pct_change().add_suffix("_ret")
    out = pd.concat([raw, rets], axis=1)
    return out


def fetch_macro():
    from fredapi import Fred
    key = os.environ.get("FRED_API_KEY", "PASTE_YOUR_FRED_KEY_HERE")
    fred = Fred(api_key=key)
    print("Downloading macro series...")
    cols = {}
    for code in MACRO:
        try:
            s = fred.get_series(code, observation_start=START)
            s.index = pd.to_datetime(s.index)
            lag = RELEASE_LAG_DAYS.get(code, DEFAULT_LAG)
            # shift forward by release lag, then forward-fill onto daily calendar
            s = s.shift(freq=f"{lag}D")
            cols[code] = s
            print(f"  ok  {code:14s} {MACRO[code]}")
        except Exception as e:
            print(f"  FAIL {code:14s} {e}")
    df = pd.DataFrame(cols)
    daily = df.reindex(pd.date_range(START, pd.Timestamp.today(), freq="D")).ffill()
    return daily


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    prices = fetch_prices()
    prices.to_parquet(f"{DATA_DIR}/prices.parquet")
    print(f"Saved prices: {prices.shape}")

    macro = fetch_macro()
    macro.to_parquet(f"{DATA_DIR}/macro.parquet")
    print(f"Saved macro:  {macro.shape}")

    print("\nDone. Next: python explore.py")


if __name__ == "__main__":
    main()
