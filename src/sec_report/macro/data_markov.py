#!/usr/bin/env python3
"""
Script: macro_data_analysis_markov.py
Description: Enhanced retrieval and analysis of macroeconomic indicators from FRED, BLS,
and market data.  Fixes previously‑observed unit / scaling errors, computes statistics on
economically‑meaningful transforms (e.g., YoY % changes for level indices), and performs
regime‑switching Markov analysis on all key spreads and risk‑appetite ratios—while preserving
the original console output format.

Usage:
    python macro_data_analysis_markov.py
"""

import math
import os
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import requests
from fredapi import Fred
import yfinance as yf
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

# -------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------
FRED_API_KEY = os.getenv("FRED_API_KEY")
BLS_API_KEY = os.getenv("BLS_API_KEY")
if not FRED_API_KEY:
    print("[WARNING] FRED_API_KEY is not set; FRED data may be unavailable.")
if not BLS_API_KEY:
    print("[WARNING] BLS_API_KEY is not set; BLS data may be unavailable.")

LOOKBACK_MONTHS = 60           # 5‑year window for percentiles & z‑scores
DELTA_INTERVALS = [1, 3, 12, 36, 60]  # months ago

# delta display conventions: 'bp' = basis‑points, 'pct' = percentage‑points
SERIES_TYPE = {
    # rate‑based items → basis‑points
    'US 10-Year Treasury':                      'bp',
    '3-Month Treasury':                         'bp',
    'US 30-Year Treasury':                      'bp',
    'US 2-Year Treasury':                       'bp',
    'Federal Funds Rate':                       'bp',
    'High Yield OAS':                           'bp',
    'Corporate Bond Spread (BAA-10Y)':          'bp',
    'Term Spread (10Y - 3M)':                   'bp',
    '30Y-10Y Spread':                           'bp',
    'Mortgage-10Y Spread':                      'bp',

    # spreads / ratios → percent (already expressed as ratios/percent)
    'High-Beta / Low-Vol Ratio':                'pct',
    'Copper-Gold Ratio':                        'pct',
}
# 0) default series kind
SERIES_TYPE_DEFAULT = 'abs'

# in compute_metrics()



# -------------------------------------------------------------------
# DIRECTION MAP ------------------------------------------------------
# +1  → higher values = tighter / more "stress"
# -1  → lower values = tighter / more "stress"
DIRECTION = {
    # Higher = stress
    'Unemployment Rate':                        +1,
    'High Yield OAS':                           +1,
    'Corporate Bond Spread (BAA-10Y)':          +1,
    'Financial Conditions Index':               +1,
    'Continuing Claims':                        +1,
    'Initial Jobless Claims':                   +1,

    # Lower / negative = stress
    'Term Spread (10Y - 3M)':                   -1,
    '30Y-10Y Spread':                           -1,
    'Copper-Gold Ratio':                        -1,
    'High-Beta / Low-Vol Ratio':                -1,
    # by default series not listed assume +1
}

# DATA‑TRANSFORM MAP -------------------------------------------------
# For level indices that trend over time (e.g., GDP, CPI) calculate YoY % change
# *before* computing statistics so ranks are economically interpretable.
TRANSFORM = {
    'CPI (All Items)':                         'yoy_pct',
    'PPI (All Items)':                         'yoy_pct',
    'Industrial Production Index':             'yoy_pct',
    'Retail Sales':                            'yoy_pct',
    'Gross Domestic Product':                  'yoy_pct',
    'Core Capital Goods Orders':               'yoy_pct',
    'Durable Goods Ex-transport':              'yoy_pct',
    'Housing Starts':                          'yoy_pct',
    'Building Permits':                        'yoy_pct',
    'Case-Shiller Home Price Index':           'yoy_pct',
    'Fed Balance Sheet Assets':                'yoy_pct',
    'M2 Money Stock':                          'yoy_pct',
    'M1':                                      'yoy_pct',
    'Bank Credit: All Commercial Banks':       'yoy_pct',
    'WTI Oil Price':                           'yoy_pct',
    'Gold Price (USD/oz)':                     'raw',
    'Copper Price':                            'raw',
    'USD Index':                               'yoy_pct',
}

# -------------------------------------------------------------------
# INIT
# -------------------------------------------------------------------
fred = Fred(api_key=FRED_API_KEY or "")

_MACRO_ERROR = False

def _note_macro_error() -> None:
    global _MACRO_ERROR
    _MACRO_ERROR = True

def _reset_macro_error() -> None:
    global _MACRO_ERROR
    _MACRO_ERROR = False

def _macro_cache_path() -> Path:
    cache_dir = Path(__file__).resolve().parents[2] / "data" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "macro_data.json"

def _load_macro_cache() -> dict:
    path = _macro_cache_path()
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception as e:
        print(f"[WARN] Failed to read macro data cache: {e}")
        return {}

def _save_macro_cache(cache: dict) -> None:
    try:
        path = _macro_cache_path()
        path.write_text(json.dumps(cache, indent=2, sort_keys=True))
    except Exception as e:
        print(f"[WARN] Failed to write macro data cache: {e}")

# -------------------------------------------------------------------
# HELPERS
# -------------------------------------------------------------------
def retrieve_fred_data(series_id: str) -> pd.Series:
    """
    Fetch 6 years of history from FRED and convert to month‑end.
    """
    try:
        s = fred.get_series(
            series_id,
            observation_start=(datetime.now() - pd.DateOffset(years=6))
        ).dropna()

        freq = pd.infer_freq(s.index)

        # Quarterly → monthly
        if freq and freq.upper().startswith('Q'):
            s = s.resample('ME').ffill()
        else:
            # Daily / weekly → month‑end last‑observation
            s = s.resample('ME').last()

        # Standardise to timestamped month‑end index
        s.index = s.index.to_period('M').to_timestamp('M')
        return s
    except Exception as e:
        _note_macro_error()
        print(f"[WARN] Error retrieving {series_id}: {e}")
        return pd.Series(dtype=float)


def transform_series(series: pd.Series, method: str) -> pd.Series:
    """
    Economically‑meaningful transformation prior to stats.
    """
    try:
        if method == 'yoy_pct':
            base = series.shift(12)
            pct  = np.where(base == 0, np.nan,
                            (series / base - 1) * 100.0)
            return pd.Series(pct, index=series.index)
        if method == 'mom_pct':
            base = series.shift(1)
            pct  = np.where(base == 0, np.nan,
                            (series / base - 1) * 100.0)
            return pd.Series(pct, index=series.index)
        return series
    except Exception as e:
        _note_macro_error()
        print(f"[WARN] Error in transform_series ({method}): {e}")
        return pd.Series(dtype=float)


def format_delta(old: float, cur: float, kind: str) -> str:
    """
    Format deltas as bp (for rates/spreads) or absolute p.p. change
    (for series expressed as % or ratios).
    """
    try:
# in format_delta()
        if kind == 'abs':
            diff  = cur - old
            sign  = "+" if diff >= 0 else ""
            return f"{old:,.0f} ({sign}{diff:,.0f})"
        # kind == 'pct' → always show percentage‑point change
        diff = cur - old
        sign = "+" if diff >= 0 else ""
        return f"{old:.3f} ({sign}{diff:.2f} pp)"
    except Exception as e:
        _note_macro_error()
        print(f"[WARN] Error formatting delta: {e}")
        return "N/A"


def compute_metrics(series: pd.Series, name: str) -> dict:
    """
    Compute current level, multi‑horizon deltas, directed percentiles,
    and directed z‑score.
    """
    metrics = {}
    kind = SERIES_TYPE.get(name, SERIES_TYPE_DEFAULT)
    direc = DIRECTION.get(name, +1)

    if series.empty or series.dropna().empty:
        metrics.update({
            'current': 'N/A', 'z_score': 'N/A',
            **{f'{m}_months_ago': 'N/A' for m in DELTA_INTERVALS},
            'LTM_percentile': 'N/A', '5yr_percentile': 'N/A'
        })
        return metrics

    series = series.dropna()

    # Direction‑adjusted series for ranking / z‑score
    dir_series = direc * series
    cur        = series.iloc[-1]
    cur_dir    = dir_series.iloc[-1]

    metrics['current'] = round(cur, 3)

    # multi‑horizon deltas
    for m in DELTA_INTERVALS:
        try:
            old = series.iloc[-(m + 1)]
            metrics[f'{m}_months_ago'] = format_delta(old, cur, kind)
        except Exception:
            metrics[f'{m}_months_ago'] = 'N/A'

    # LTM percentile (exclude current observation)
    try:
        window_12 = dir_series[-13:-1].dropna()
        if len(window_12) >= 6:
            pctl = np.sum(window_12 <= cur_dir) / len(window_12) * 100.0
            metrics['LTM_percentile'] = round(pctl, 2)
        else:
            metrics['LTM_percentile'] = 'N/A'
    except Exception:
        metrics['LTM_percentile'] = 'N/A'

    # 5‑year percentile
    try:
        window_60 = dir_series[-LOOKBACK_MONTHS:].dropna()
        if len(window_60) >= 24:
            pctl = np.sum(window_60 <= cur_dir) / len(window_60) * 100.0
            metrics['5yr_percentile'] = round(pctl, 2)
        else:
            metrics['5yr_percentile'] = 'N/A'
    except Exception:
        metrics['5yr_percentile'] = 'N/A'

    # z‑score (directed)
    try:
        window = dir_series[-LOOKBACK_MONTHS:]
        mu, sigma = window.mean(), window.std(ddof=0)
        z = (cur_dir - mu) / sigma if sigma else math.nan
        metrics['z_score'] = round(z, 2)
    except Exception:
        metrics['z_score'] = 'N/A'

    return metrics


def print_metrics(name: str, metrics: dict) -> None:
    """Console output in original format."""
    print(f"{name} Metrics:")
    for k, v in metrics.items():
        print(f"    {k}: {v}")
    print("-" * 60)

# -------------------------------------------------------------------
# MARKOV REGIME‑SWITCHING HELPERS
# -------------------------------------------------------------------
def fit_markov(series: pd.Series, k: int = 2):
    """
    Fit a mean‑switching, variance‑switching Markov regression.
    """
    model = MarkovRegression(
        series.dropna(),
        k_regimes=k,
        trend='c',
        switching_variance=True
    )
    return model.fit(disp=False)


def extract_regime_means(res, k: int) -> list:
    """
    Pull regime‑specific intercepts regardless of parameter naming.
    """
    means = [np.nan] * k
    for pname, val in res.params.items():
        if ('const' in pname or 'intercept' in pname):
            digits = [d for d in pname if d.isdigit()]
            idx = int(digits[-1]) if digits else 0
            if 0 <= idx < k:
                means[idx] = float(val)
    return means


def rolling_regime_flag(series: pd.Series, lookback: int = 24,
                        z_thresh: float = 1.5) -> pd.Series:
    z = (series - series.rolling(lookback).mean()) / series.rolling(lookback).std()
    return (z.abs() > z_thresh).astype(int)

def fetch_gold_front_month(start_year=None):
    """
    Front-month COMEX gold futures (GC=F) — USD per troy ounce.

    Returns
    -------
    pd.Series  (index = month-end Timestamp, name = 'Gold Price (USD/oz)')
    """
    try:
        # ---------- 1) Full daily history ---------------------------------
        gold_raw = yf.download(
            "GC=F",
            period="max",
            interval="1d",
            auto_adjust=False,
            progress=False
        )
        if gold_raw.empty:
            raise ValueError("Yahoo returned an empty DataFrame.")

        # ---------- 2) Collapse to month-end ------------------------------
        # gold_raw['Adj Close'] is *DataFrame* (shape = (n, 1)); squeeze → Series
        gold = (
            gold_raw["Adj Close"]
            .squeeze("columns")          # now a Series, not DataFrame
            .resample("M")
            .last()
        )
        gold.index = gold.index.to_period("M").to_timestamp("M")
        gold.name  = "Gold Price (USD/oz)"

        if start_year:
            gold = gold[gold.index >= f"{start_year}-01-31"]

        first, last = gold.index[0].date(), gold.index[-1].date()
        print(f"[info] GC=F: {len(gold)} monthly observations "
              f"({first} → {last})")

        return gold

    except Exception as e:
        _note_macro_error()
        print(f"[error] GC=F download failed → {e}. "
              "Returning empty Series so the notebook keeps going.")
        return pd.Series(dtype=float, name="Gold Price (USD/oz)")
# -------------------------------------------------------------------
# MAIN WORKFLOW
# -------------------------------------------------------------------
def get_macro_metrics() -> dict:
    cache = _load_macro_cache()
    today = datetime.utcnow().date().isoformat()
    cached = cache.get("macro_metrics")
    if cached and cached.get("as_of") == today:
        cached_result = cached.get("result")
        if isinstance(cached_result, dict):
            return cached_result

    _reset_macro_error()
    fred_metrics = {}
    bls_metrics  = {}
    markov_info  = {}
    raw          = {}

    print("Starting 5‑year enhanced macroeconomic data analysis…")

    # --- 1) Base FRED series --------------------------------------------------
    indicators = {
        # Yields & curve
        'US 10-Year Treasury':           'DGS10',
        'US 2-Year Treasury':            'DGS2',
        '3-Month Treasury':              'DGS3MO',
        'US 30-Year Treasury':           'DGS30',
        'Federal Funds Rate':            'FEDFUNDS',
        'ACM Term Premium (10Y)':        'THREEFYTP10',
        'Term Spread (10Y - 3M)':        'T10Y3M',

        # Credit stress
        'High Yield OAS':                'BAMLH0A0HYM2',
        'Corporate Bond Spread (BAA-10Y)': 'BAA10Y',

        # Business surveys & sentiment
        'Philly Fed New Orders':         'NOCDFSA066MSFRBPHI',
        'Consumer Sentiment':            'UMCSENT',

        # Labor
        'Unemployment Rate':             'UNRATE',
        'JOLTS Quits Rate':              'JTSQUR',
        'Avg Weekly Hours: Manufacturing': 'AWHMAN',
        'Continuing Claims':             'CCSA',
        'Initial Jobless Claims':        'ICSA',
        'Sahm Rule Recession Indicator': 'SAHMCURRENT',
        'Labor Force Participation Rate': 'CIVPART',

        # Housing
        'Housing Starts':                'HOUST',
        'Building Permits':              'PERMIT',
        '30‑Yr Mortgage Rate':           'MORTGAGE30US',
        'Case-Shiller Home Price Index': 'CSUSHPISA',
        'Existing Home Sales':           'EXHOSLUSM495S',

        # Activity & prices
        'Gross Domestic Product':        'GDP',
        'Retail Sales':                  'RSAFS',
        'Industrial Production Index':   'INDPRO',
        'Core Capital Goods Orders':     'NEWORDER',
        'Durable Goods Ex-transport':    'DGORDER',
        'CPI (All Items)':               'CPIAUCSL',
        'PPI (All Items)':               'PPIACO',

        # Liquidity & money
        'Fed Balance Sheet Assets':      'WALCL',
        'M2 Money Stock':                'M2SL',
        'M1':                            'M1SL',
        'Bank Credit: All Commercial Banks': 'TOTBKCR',
        'Financial Conditions Index':    'NFCI',

        # Markets & commodities
        'S&P 500':                       'SP500',
        'CBOE Volatility Index':         'VIXCLS',
        'Copper Price':                  'PCOPPUSDM',
        'WTI Oil Price':                 'DCOILWTICO',

        # International
        'USD Index':                     'DTWEXBGS',
        'South Korea Exports (vol idx)': 'XTEXVA01KRM667S',
        'US Trade Balance':              'BOPGSTB',
        '5-Year Breakeven Inflation Rate': 'T5YIE',
    }

    for name, sid in indicators.items():
        print(f"Retrieving {name} ({sid})…")
        s_raw = retrieve_fred_data(sid)
        raw[name] = s_raw

        s_trans = transform_series(s_raw, TRANSFORM.get(name, 'raw'))
        metrics = compute_metrics(s_trans, name)
        fred_metrics[name] = metrics
        print_metrics(name, metrics)

    gdp_levels = {}
    gdp_cagr_5y = None
    gdp_series = raw.get("Gross Domestic Product")
    if gdp_series is not None and not gdp_series.dropna().empty:
        gdp_series = gdp_series.dropna().sort_index()
        current_value = float(gdp_series.iloc[-1])
        last_date = gdp_series.index[-1]
        lookback_date = last_date - pd.DateOffset(years=5)
        past_series = gdp_series[gdp_series.index <= lookback_date]
        if past_series.empty:
            past_value = float(gdp_series.iloc[0])
            past_date = gdp_series.index[0]
        else:
            past_value = float(past_series.iloc[-1])
            past_date = past_series.index[-1]
        lookback_years = max((last_date - past_date).days / 365.25, 0)
        gdp_levels["current"] = current_value
        gdp_levels["5_years_ago"] = past_value
        gdp_levels["60_months_ago"] = past_value
        gdp_levels["lookback_years"] = lookback_years
        try:
            if lookback_years > 0 and past_value > 0 and current_value > 0:
                gdp_cagr_5y = (current_value / past_value) ** (1 / lookback_years) - 1
        except Exception:
            gdp_cagr_5y = None

    # --- 2) Non‑FRED market data via yfinance -------------------------------
    def yf_to_series(df: pd.DataFrame, field: str = 'Adj Close') -> pd.Series:
        if isinstance(df.columns, pd.MultiIndex):
            return df[field].iloc[:, 0].dropna()
        return df[field].dropna()

    # Gold futures (monthly)
    #gold_raw = yf.download(
    #    "GC=F",
    #    start=f"{datetime.now().year-6}-01-01",
    #    interval="1mo",
    #    auto_adjust=False,
    #    progress=False
    #)
    gold = fetch_gold_front_month(start_year=datetime.now().year - 6)#yf_to_series(gold_raw, 'Adj Close')
    print(gold)
    gold.index = gold.index.to_period('M').to_timestamp('M')
    raw['Gold Price (USD/oz)'] = gold

    gold_trans = transform_series(gold, TRANSFORM['Gold Price (USD/oz)'])
    fred_metrics['Gold Price (USD/oz)'] = compute_metrics(gold_trans, 'Gold Price (USD/oz)')
    print_metrics('Gold Price (USD/oz)', fred_metrics['Gold Price (USD/oz)'])

    # High‑beta / Low‑vol factor ratio
    hb_lv_raw = yf.download(
        ["SPHB", "SPLV"],
        start=f"{datetime.now().year-6}-01-01",
        interval="1mo",
        auto_adjust=False,
        progress=False
    )
    sphb = yf_to_series(hb_lv_raw.xs('SPHB', level=1, axis=1))
    splv = yf_to_series(hb_lv_raw.xs('SPLV', level=1, axis=1))
    for s in (sphb, splv):
        s.index = s.index.to_period('M').to_timestamp('M')
    ratio_hb_lv = (sphb / splv).dropna()
    raw['High-Beta / Low-Vol Ratio'] = ratio_hb_lv

    ratio_trans = transform_series(ratio_hb_lv, TRANSFORM.get('High-Beta / Low-Vol Ratio', 'raw'))
    fred_metrics['High-Beta / Low-Vol Ratio'] = compute_metrics(ratio_trans, 'High-Beta / Low-Vol Ratio')
    print_metrics('High-Beta / Low-Vol Ratio', fred_metrics['High-Beta / Low-Vol Ratio'])

    # Harmonise Copper to month‑end
    if 'Copper Price' in raw:
        raw['Copper Price'] = (
            raw['Copper Price']
            .resample('ME').last()
            .reindex(gold.index)
        )

    # --- 3) Construct derived spreads & ratios ------------------------------
    spreads = {
        '30Y-10Y Spread':      ('US 30-Year Treasury', 'US 10-Year Treasury', 'subtract'),
        'Copper-Gold Ratio':   ('Copper Price', 'Gold Price (USD/oz)', 'divide'),
        'Mortgage-10Y Spread': ('30‑Yr Mortgage Rate', 'US 10-Year Treasury', 'subtract'),
    }

    for name, (a, b, op) in spreads.items():
        if a not in raw or b not in raw:
            print(f"[INFO] Skipping {name}: missing component(s).")
            continue
        if op == 'subtract':
            s = raw[a] - raw[b]
        elif op == 'divide':
            s = raw[a] / raw[b]
        else:
            continue
        s = s.dropna()
        raw[name] = s
        SERIES_TYPE.setdefault(name, 'bp' if op == 'subtract' else 'pct')
        s_trans = transform_series(s, TRANSFORM.get(name, 'raw'))
        fred_metrics[name] = compute_metrics(s_trans, name)
        print_metrics(name, fred_metrics[name])

    # --- 4) Example BLS series ---------------------------------------------
    try:
        url = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
        payload = {
            "seriesid": ["LNS14000000"],
            "registrationkey": BLS_API_KEY,
            "startyear": datetime.now().year - 6,
            "endyear": datetime.now().year
        }
        resp = requests.post(url, json=payload, headers={'Content-type': 'application/json'})
        resp.raise_for_status()
        data = resp.json()['Results']['series'][0]['data']
        df = pd.DataFrame(data)
        df['date'] = pd.to_datetime(df['year'] + df['period'].str.replace('M', ''), format='%Y%m')
        df.set_index('date', inplace=True)
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df = df['value'].sort_index()
        df.index = df.index.to_period('M').to_timestamp('M')
        bls_metrics = compute_metrics(df, 'Unemployment Rate')
        print_metrics("BLS Unemployment Rate", bls_metrics)
    except Exception as e:
        _note_macro_error()
        print(f"[WARN] Error retrieving BLS data: {e}")

    # --- 5) Markov regime‑switching analysis -------------------------------
    markov_targets = [
        'Term Spread (10Y - 3M)',
        '30Y-10Y Spread',
        'Copper-Gold Ratio',
        'High-Beta / Low-Vol Ratio',
    ]

    for target in markov_targets:
        if target not in raw or raw[target].dropna().empty:
            print(f"[INFO] Skipping Markov for {target}: no data.")
            continue

        ts = raw[target].dropna().asfreq('ME')   # ensure month-end frequency
        try:
            if len(ts) > 100:
                res    = fit_markov(ts, k=2)
                means  = extract_regime_means(res, 2)
                direc  = DIRECTION.get(target, +1)
                stress_state = int(np.nanargmax(means) if direc == +1 else np.nanargmin(means))
                stress_prob  = res.smoothed_marginal_probabilities[stress_state]
                markov_info[target] = float(stress_prob.iloc[-1])
                print(f"{target} stress probability (latest): {stress_prob.iloc[-1]:.2%}")
            else:
                flag = rolling_regime_flag(ts * DIRECTION.get(target, +1))
                markov_info[target] = int(flag.iloc[-1])
                print(f"{target} stress flag (latest): {flag.iloc[-1]}")
        except Exception as e:
            _note_macro_error()
            print(f"[WARN] Markov analysis failed for {target}: {e}")

    print("Data analysis script completed successfully.")
    result = {
        "fred_metrics": fred_metrics,
        "bls_metrics":  bls_metrics,
        "markov_info":  markov_info,
        "gdp_levels":   gdp_levels,
        "gdp_cagr_5y":  gdp_cagr_5y,
        "as_of":        datetime.now().strftime("%Y-%m-%d"),
    }
    if not _MACRO_ERROR:
        cache["macro_metrics"] = {"as_of": today, "result": result}
        _save_macro_cache(cache)
    else:
        print("[WARN] Macro data errors detected; skipping cache write.")
    return result

# -------------------------------------------------------------------
# ENTRY POINT
# -------------------------------------------------------------------
def main() -> None:
    _ = get_macro_metrics()

if __name__ == '__main__':
    main()
