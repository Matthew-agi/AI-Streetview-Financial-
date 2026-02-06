#!/usr/bin/env python3
"""
Script: macro_data_analysis.py
Description: Enhanced retrieval and analysis of macroeconomic indicators from FRED and BLS.
Calculates latest, 1-month, 3-month, 12-month, 3-year, and 5-year historical values,
as well as LTM and 5-year percentiles.
Usage:
    python macro_data_analysis.py
"""

import os
import pandas as pd
from fredapi import Fred
import requests
from datetime import datetime

FRED_API_KEY = os.getenv("FRED_API_KEY")
BLS_API_KEY = os.getenv("BLS_API_KEY")
if not FRED_API_KEY:
    print("[WARNING] FRED_API_KEY is not set; FRED data may be unavailable.")
if not BLS_API_KEY:
    print("[WARNING] BLS_API_KEY is not set; BLS data may be unavailable.")

fred = Fred(api_key=FRED_API_KEY or "")

def retrieve_fred_data(series_id):
    try:
        data = fred.get_series(series_id, observation_start=(datetime.now() - pd.DateOffset(years=6)))
        return data.dropna()
    except Exception as e:
        print(f"Error retrieving FRED data for series {series_id}: {e}")
        return pd.Series([])

def compute_metrics(series):
    intervals = [1, 3, 12, 36, 60]  # months ago
    metrics = {}
    
    try:
        metrics['current'] = series.iloc[-1]
    except Exception as e:
        print(f"Error getting current value: {e}")
        metrics['current'] = 'N/A'
        
    for interval in intervals:
        try:
            metrics[f'{interval}_months_ago'] = series.iloc[-(interval + 1)]
        except IndexError:
            metrics[f'{interval}_months_ago'] = 'N/A'
        except Exception as e:
            print(f"Error computing {interval}_months_ago metric: {e}")
            metrics[f'{interval}_months_ago'] = 'N/A'
    
    try:
        ltm_values = series[-12:]
        metrics['LTM_percentile'] = round(ltm_values.rank(pct=True).iloc[-1] * 100, 2)
    except Exception as e:
        print(f"Error computing LTM percentile: {e}")
        metrics['LTM_percentile'] = 'N/A'
    
    try:
        five_year_values = series[-60:]
        metrics['5yr_percentile'] = round(five_year_values.rank(pct=True).iloc[-1] * 100, 2)
    except Exception as e:
        print(f"Error computing 5-year percentile: {e}")
        metrics['5yr_percentile'] = 'N/A'
    
    return metrics

def print_metrics(name, metrics):
    print(f"{name} Metrics:")
    for k, v in metrics.items():
        print(f"    {k}: {v}")
    print("-" * 60)

def get_macro_metrics():
    """
    Retrieves and computes metrics for macroeconomic indicators from FRED and BLS.
    Returns:
        dict: {
            "fred_metrics": {indicator_name: metrics, ...},
            "bls_metrics": bls_metrics
        }
    """
    fred_metrics = {}
    indicators = {
        'CPI (All Items)': 'CPIAUCSL',
        'PPI (All Items)': 'PPIACO',
        'Federal Funds Rate': 'FEDFUNDS',
        'US 10-Year Treasury': 'DGS10',
        'US 2-Year Treasury': 'DGS2',
        'US 30-Year Treasury': 'DGS30',  # 30-Year Treasury added
        'Industrial Production Index': 'INDPRO',
        'Retail Sales': 'RSAFS',
        'Unemployment Rate': 'UNRATE',
        'USD Index': 'DTWEXBGS',
        # Confidence Indicators
        'Consumer Sentiment': 'UMCSENT',
        #'Small Business Optimism': 'SBOITOTL',
        'S&P 500': 'SP500',
        'Gross Domestic Product': 'GDP',
        'Dow Jones Industrial Average': 'DJIA',
        #'Delinquency Rate on Consumer Loans, All Commercial Banks': 'DRCLACBS',
        'Delinquency Rate on Business Loans, All Commercial Banks' : 'DRBLACBS',
        'M2': 'M2SL',
        'M1': 'M1SL',
        'Sahm Rule Recession Indicator': 'SAHMCURRENT',
        # Housing Market
        'Housing Starts': 'HOUST',
        'Existing Home Sales': 'EXHOSLUSM495S',
        'Case-Shiller Home Price Index': 'CSUSHPISA',
        # Labor Market
        'Initial Jobless Claims': 'ICSA',
        # Financial Conditions
        'Corporate Bond Spread (BAA-10Y)': 'BAA10Y',
        'Financial Conditions Index': 'NFCI',
        # Commodities
        'WTI Oil Price': 'DCOILWTICO',
        'Copper Price': 'PCOPPUSDM',
        # Inflation Expectations
        '5-Year Breakeven Inflation Rate': 'T5YIE',
        # International Trade
        'US Trade Balance': 'BOPGSTB',
        'Export Price Index (End Use): Nonmonetary Gold': 'IQ12260',
        'CBOE Volatility Index': 'VIXCLS',
        'Labor Force Participation Rate': 'CIVPART',

    }

    print("Starting 5-year enhanced macroeconomic data analysis...")

    # Process Fred indicators
    for name, series_id in indicators.items():
        print(f"Retrieving {name} ({series_id})...")
        series = retrieve_fred_data(series_id)
        metrics = compute_metrics(series)
        fred_metrics[name] = metrics
        print_metrics(name, metrics)

    # Process BLS Unemployment Rate
    bls_metrics = {}
    try:
        bls_url = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
        headers = {'Content-type': 'application/json'}
        bls_payload = {
            "seriesid": ["LNS14000000"],
            "registrationkey": BLS_API_KEY,
            "startyear": datetime.now().year - 6,
            "endyear": datetime.now().year
        }
        response = requests.post(bls_url, json=bls_payload, headers=headers)
        data = response.json()
        bls_series = data['Results']['series'][0]['data']
        bls_df = pd.DataFrame(bls_series)
        bls_df['date'] = pd.to_datetime(
            bls_df['year'] + bls_df['period'].str.replace('M', ''), format='%Y%m'
        )
        bls_df.set_index('date', inplace=True)
        bls_df.sort_index(inplace=True)
        bls_df['value'] = pd.to_numeric(bls_df['value'], errors='coerce')
        bls_metrics = compute_metrics(bls_df['value'])
        print_metrics("BLS Unemployment Rate", bls_metrics)
    except Exception as e:
        print(f"Error retrieving or processing BLS data: {e}")
        bls_metrics = {}

    print("Data analysis script completed successfully.")
    return {"fred_metrics": fred_metrics, "bls_metrics": bls_metrics}

def main():
    results = get_macro_metrics()
    print(results)
    # Additional processing using the 'results' dictionary can be done here if needed

if __name__ == '__main__':
    main()
