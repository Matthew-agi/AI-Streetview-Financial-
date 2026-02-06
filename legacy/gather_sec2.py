import os
import statistics
import requests
import json
import sys
import io
from typing import Optional, Tuple, Union, Dict, Any
import re
# ----------------------------------------------------------------------
# New or Updated Imports
# ----------------------------------------------------------------------
from datetime import date, timedelta, datetime
# Import the necessary functions from our modules
from tenk_parse2 import (
    get_filings,
    get_most_recent_filing_data,
    download_10k_html,
    extract_item1_text,
    analyze_business_section,
    parse_competitors
)
#from table_parse2 import (
#    remove_display_none_elements,
#    extract_tables_manually,
#    write_tables_to_html,
#    analyze_financial_tables,
#    parse_financial_data,
#    compute_ebitda_and_ratios,
#    fetch_html
#)
from table_parse3 import (
    remove_display_none_elements,
    extract_tables_as_json,
    write_tables_to_html,
    analyze_financial_tables,
    parse_financial_data,
    compute_ebitda_and_ratios
)
from get_ltm import get_stock_info  # now including usage of revenue/eps/net_income
from query_r1 import (generate_investment_report, 
                      generate_valuation_section, 
                      generate_risks_and_catalysts_section, 
                      generate_industry_and_competitive_section, 
                      generate_management_and_governance_section,
                      generate_executive_summary,
                      generate_thesis_and_insight,
                      generate_porters_five_forces_analysis

)
from get_macro import get_macro_metrics
from macro_eval import generate_macro_environment_section
from eightk_parse import get_all_item5_data
from nef14a_parse import get_governance_data
from form4_parse import get_latest_form4_trades

# Import valuation functions from the new module
from valuations import (
    calculate_dcf,
    calculate_ddm_constant,
    calculate_eva,
    relative_valuation,
    calculate_change_in_nwc,
    compute_enterprise_value,
    compute_wacc,
    _safe_pct,
    relative_multiple,
    scenario_analysis_dcf,
    scenario_analysis_eva
)

from tenk_get_shares import (
    extract_pre_item1,
    analyze_pre_item1_section,
    parse_shares_outstanding
)
import time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

def _build_retrying_session(total=10, backoff_factor=1.5):
    """Return a requests.Session with sane retry defaults."""
    retry = Retry(
        total=total,                # max total retries
        connect=total,
        read=total,
        status=total,
        allowed_methods=["HEAD", "GET", "POST", "PUT", "PATCH", "DELETE"],
        status_forcelist=[429, 500, 502, 503, 504],
        backoff_factor=backoff_factor,  # 1, 2, 4, 8 … seconds
    )
    adapter = HTTPAdapter(max_retries=retry)
    s = requests.Session()
    s.mount("https://", adapter)
    s.mount("http://",  adapter)
    return s

HTTP_SESSION = _build_retrying_session()

# ----------------------------------------------------------------------
# 1.  Generic LLM call wrapper (application‑level redundancy)
# ----------------------------------------------------------------------
def call_r1_api(
        fn,                          # e.g.  generate_executive_summary
        *args,                       # positional args for fn
        max_retries=3,
        backoff=5.0,                 # exponential back‑off base (sec)
        fallback_fn=None,            # alternative provider
        **kwargs):                   # keyword args for fn
    """
    Wrapper that retries (a) network exceptions from requests,
    (b) malformed payloads where 'choices' is missing/empty.
    If all attempts fail *and* fallback_fn is supplied, switches to it.
    Returns the raw dict (so downstream code remains unchanged).
    """
    for attempt in range(1, max_retries + 1):
        try:
            resp = fn(*args, **kwargs)          # <-- your existing SDK call
            if resp and resp.get("choices"):
                return resp                     # success
            raise ValueError("Malformed response – missing 'choices'")
        except Exception as exc:
            print(f"[ERROR] {fn.__name__} failed "
                  f"(attempt {attempt}/{max_retries}): {exc}")
            if attempt < max_retries:
                time.sleep(backoff ** attempt)  # 2, 4, 8 seconds …
                continue
            # attempts exhausted – fall back?
            if fallback_fn:
                print("[INFO] switching to fallback provider …")
                try:
                    resp = fallback_fn(*args, **kwargs)
                    if resp and resp.get("choices"):
                        return resp
                    raise ValueError("Fallback also malformed")
                except Exception as exc2:
                    print(f"[CRITICAL] fallback provider failed: {exc2}")
            # give up – propagate last exception
            raise

# ----------------------------------------------------------------------
# 2.  Safe extraction helpers (never throw KeyError again)
# ----------------------------------------------------------------------
def safe_message(resp, idx=0):
    """
    Returns the idx‑th message dict or an empty dict if missing.
    """
    try:
        return resp.get("choices", [])[idx].get("message", {})
    except Exception:
        return {}

def safe_content(resp, idx=0, default=""):
    """
    Returns `resp['choices'][idx]['message']['content']`
    or `default` if anything is missing.
    """
    return safe_message(resp, idx).get("content", default)

# ----------------------------------------------------------------------
# Helper: Grab historical share prices for each year from Alpaca
# ----------------------------------------------------------------------
def get_historical_share_prices_for_years(ticker, years, api_key_id, api_secret_key):
    """
    For each year in `years`, fetch a historical share price from Alpaca near
    the end of that year (e.g. December 31).
    
    Returns: dict of { year: float or None } for the share price.
    We'll do a simple approach:
      - Attempt to pull the daily bar for the last trading day in December 
        for that year. If not found, try a small fallback window.
    """
    prices = {}
    base_url = "https://data.alpaca.markets/v2/stocks"
    
    # Ugly but straightforward approach: We look at the last day of December for each year.
    # We'll try a small range around that day to find at least one bar.
    # If it fails, we put None.
    
    headers = {
        "APCA-API-KEY-ID": api_key_id,
        "APCA-API-SECRET-KEY": api_secret_key
    }
    
    for y in years:
        year_end = date(int(y), 12, 31)
        start_day = year_end - timedelta(days=5)   # fallback window
        end_day   = year_end + timedelta(days=1)   # slightly over
        start_str = start_day.isoformat()
        end_str   = end_day.isoformat()
        
        # We'll fetch daily bars from start_day to end_day
        bars_url = f"{base_url}/{ticker}/bars"
        params = {
            "start": f"{start_str}T00:00:00Z",
            "end": f"{end_str}T23:59:59Z",
            "limit": 10,  # we only need a few daily bars
            "timeframe": "1Day"
        }
        
        try:
            resp = requests.get(bars_url, headers=headers, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            
            # data should have "bars": [...]
            bars = data.get("bars", [])
            if not bars:
                print(f"[WARN] No daily bars returned for {ticker} in year {y}")
                prices[y] = None
                continue
            
            # We want the last bar in that range (closest to Dec 31).
            # The API typically returns them in ascending order of time.
            last_bar = bars[-1]
            close_price = last_bar.get("c")
            prices[y] = close_price if close_price is not None else None
            if prices[y] is not None:
                print(f"[INFO] Fetched EOY close price for {ticker}, year {y}: {prices[y]}")
            else:
                print(f"[WARN] Could not parse EOY close price for {ticker}, year {y}")
        
        except Exception as e:
            print(f"[ERROR] Could not retrieve historical price for {ticker}, year {y}: {e}")
            prices[y] = None

    return prices

# ----------------------------------------------------------------------
# Helper function: compute_company_valuations_by_year
# ----------------------------------------------------------------------

def compute_company_valuations_by_year(company_data, share_price_map,
                                       shares_outstanding_str,
                                       stock_info, macro_data):
    valuations_by_year = {}
    metrics = company_data.get("metrics_results", {})
    if not metrics:
        print("[ERROR] No metrics results available for valuation.")
        return valuations_by_year

    try:
        shares_int = int(re.sub(r"[^\d]", "", shares_outstanding_str)) if shares_outstanding_str else None
    except:
        shares_int = None
        print("[WARN] Could not parse shares_outstanding_str into integer for actual valuation.")

    sorted_years = sorted(metrics.keys())
    risk_free_rate = (_safe_pct(
        macro_data["fred_metrics"]["US 10-Year Treasury"]["current"]) )
    market_risk_premium = 0.055      # or your preferred source
    beta = stock_info.get("beta")
    for i, current_year in enumerate(sorted_years):
        year_subset = sorted_years[:i + 1]
        fcf_series = []

        for idx, yr in enumerate(year_subset):
            attrs = metrics[yr]["AllAttributes"]
            EBIT = attrs.get("Operating Income", {}).get("value") or attrs.get("Operating Income (EBIT)", {}).get("value")
            depreciation = attrs.get("Depreciation", {}).get("value")
            capex = attrs.get("Capital Expenditures", {}).get("value") or attrs.get("Capital Expenditures (CapEx)", {}).get("value")

            if None in (EBIT, depreciation, capex):
                print(f"[WARN] Skipping year {yr} due to missing EBIT/Depreciation/CapEx.")
                continue

            current_assets = attrs.get("Current Assets", {}).get("value")
            current_liabilities = attrs.get("Current Liabilities", {}).get("value")
            explicit_nwc = attrs.get("Change in Net Working Capital", {}).get("value")
            if idx == 0:
                prev_assets = None
                prev_liabilities = None
            else:
                prev_attrs = metrics[year_subset[idx - 1]]["AllAttributes"]
                prev_assets = prev_attrs.get("Current Assets", {}).get("value")
                prev_liabilities = prev_attrs.get("Current Liabilities", {}).get("value")
            nwc_change = calculate_change_in_nwc(
                current_assets=current_assets,
                current_liabilities=current_liabilities,
                previous_assets=prev_assets,
                previous_liabilities=prev_liabilities,
                explicit_change=explicit_nwc,
            )
            if nwc_change is None:
                if idx == 0:
                    nwc_change = 0
                    print(f"[WARN] Assuming zero NWC change for earliest year {yr}.")
                else:
                    nwc_change = 0
                    print(f"[WARN] Missing NWC data for {yr}. Assuming zero.")

            fcf = EBIT + depreciation - capex - nwc_change
            fcf_series.append(fcf)

        current_attrs    = metrics[current_year]["AllAttributes"]
        total_debt       = current_attrs.get("Total Debt", {}).get("value")
        interest_expense = current_attrs.get("Interest Expense", {}).get("value")
        tax_rate_info    = current_attrs.get("Effective Tax Rate", {})
        tax_rate         = _safe_pct(tax_rate_info.get("value"))

        ebitda = metrics[current_year].get("EBITDA", {}).get("value")

        # market cap for WACC
        actual_valuation = (shares_int * share_price_map.get(current_year)
                            if shares_int and share_price_map.get(current_year) else None)

        # ---------- WACC ----------
        wacc_val = compute_wacc(
            market_cap=actual_valuation,
            total_debt=total_debt,
            beta=beta,
            risk_free_rate=risk_free_rate,
            market_risk_premium=market_risk_premium,
            interest_expense=interest_expense,
            tax_rate=tax_rate
        )

        cash = current_attrs.get("Cash and Cash Equivalents", {}).get("value")
        enterprise_value = compute_enterprise_value(
            market_cap=actual_valuation,
            total_debt=total_debt,
            cash=cash,
        )
        exit_multiple = (
            relative_multiple(ebitda, enterprise_value)
            if ebitda and enterprise_value
            else None
        )

        dcf_val = (
            calculate_dcf(fcf_series, wacc_val, exit_multiple=exit_multiple)
            if fcf_series and wacc_val
            else None
        )
        #dcf_scenarios = scenario_analysis_dcf(fcf_series, 0.08, 0.02) if fcf_series else None

        dividends_total = current_attrs.get("Dividends", {}).get("value")
        shares_outstanding = current_attrs.get("Shares Outstanding", {}).get("value")
        ddm_val = (calculate_ddm_constant(dividends_total / shares_outstanding, 0.03, 0.10)
                   if dividends_total is not None and shares_outstanding else None)

        EBIT = current_attrs.get("Operating Income", {}).get("value") or current_attrs.get("Operating Income (EBIT)", {}).get("value")
        tax_info = current_attrs.get("Effective Tax Rate", {})
        tax_rate, tax_unit = tax_info.get("value"), tax_info.get("unit", "")
        tax_rate = tax_rate / 100 if tax_rate and "%" in tax_unit else tax_rate

        equity = current_attrs.get("Shareholders' Equity", {}).get("value")
        total_debt = current_attrs.get("Total Debt", {}).get("value")

        nopat = EBIT * (1 - tax_rate) if None not in (EBIT, tax_rate) else None
        invested_capital = equity + total_debt if None not in (equity, total_debt) else None

        eva_val = calculate_eva(nopat, invested_capital, wacc_val) if None not in (nopat, invested_capital) else None
        #eva_scenarios = (scenario_analysis_eva(nopat, invested_capital, 0.08)
        #                 if None not in (nopat, invested_capital) else None)

        rel_val = relative_valuation(ebitda, 10.0) if ebitda else None
        rel_mul = exit_multiple

        valuations_by_year[current_year] = {
            "WACC": wacc_val,
            "DCF": dcf_val,
            #"DCF_Scenarios": dcf_scenarios,
            "DDM": ddm_val,
            "EVA": eva_val,
            "RelativeValuation": rel_val,
            "RelativeMultipleEbitda": rel_mul,
            #"EVA_Scenarios": eva_scenarios,
            "ActualValuation": actual_valuation
        }

    return valuations_by_year

# ----------------------------------------------------------------------
# Main processing function for a company
# (amended to gather valuations by year)
# ----------------------------------------------------------------------
def process_company(ticker, stock_data, macro_data):
    """
    End-to-end processing for a single company's ticker that now incorporates:
      - analysis of shares outstanding
      - for each year of data in the (most recent) 10-K, compute valuation metrics
        plus an "actual" valuation from historical share price and share count.
    
    Returns a dict with keys including:
      - ticker
      - filing_date
      - business_analysis_json
      - business_section_text
      - pre_item1_text
      - shares_outstanding
      - competitors
      - financial_records
      - metrics_results
      - stock_info (most recent data)
      - valuations_by_year (dict of year-> valuations, including 'ActualValuation')
      - market_cap_from_shares (still computed from the latest price for convenience)
    """
    try:
        print(f"\n--- PROCESSING COMPANY: {ticker} ---")
        filings_data = get_filings(ticker, form_type="10-K", start_date="2020-04-01", end_date="2030-01-01")
        if not filings_data:
            print(f"[ERROR] No 10-K filings found for {ticker}. Returning partial result.")
            return {
                "ticker": ticker,
                "filing_date": "N/A",
                "business_analysis_json": None,
                "business_section_text": None,
                "pre_item1_text": None,
                "shares_outstanding": None,
                "competitors": [],
                "financial_records": [],
                "metrics_results": {},
                "stock_info": {},
                "valuations_by_year": {},
                "market_cap_from_shares": None
            }
        
        filing_info = get_most_recent_filing_data(filings_data)
        if not filing_info:
            print(f"[ERROR] Could not find the most recent filing data for {ticker}.")
            return {
                "ticker": ticker,
                "filing_date": "N/A",
                "business_analysis_json": None,
                "business_section_text": None,
                "pre_item1_text": None,
                "shares_outstanding": None,
                "competitors": [],
                "financial_records": [],
                "metrics_results": {},
                "stock_info": {},
                "valuations_by_year": {},
                "market_cap_from_shares": None
            }
        
        filing_date = filing_info.get("file_date", "N/A")
        
        html_data = download_10k_html(
            cik=filing_info["cik"],
            adsh_no_dashes=filing_info["adsh_no_dashes"],
            htm_filename=filing_info["htm_filename"]
        )
        if not html_data:
            print(f"[ERROR] Could not download 10-K HTML for {ticker}.")
            return {
                "ticker": ticker,
                "filing_date": filing_date,
                "business_analysis_json": None,
                "business_section_text": None,
                "pre_item1_text": None,
                "shares_outstanding": None,
                "competitors": [],
                "financial_records": [],
                "metrics_results": {},
                "stock_info": {},
                "valuations_by_year": {},
                "market_cap_from_shares": None
            }
        
        # --- Extract pre-Item1 text and the chosen Item1 text ---
        try:
            pre_item1_text = extract_pre_item1(html_data)
            item1_text = extract_item1_text(html_data)
        except Exception as e:
            print(f"[ERROR] Failed to extract pre-Item 1 and Item 1 text for {ticker}: {e}")
            pre_item1_text, item1_text = None, None
        
        # Analyze pre-Item1 text for shares outstanding
        shares_outstanding_value = None
        if pre_item1_text:
            try:
                analysis_pre_item1 = analyze_pre_item1_section(pre_item1_text)
                shares_outstanding_value = parse_shares_outstanding(analysis_pre_item1)
                if shares_outstanding_value:
                    print(f"[INFO] Found Shares Outstanding for {ticker}: {shares_outstanding_value}")
                else:
                    print(f"[WARN] GPT-4o could not identify shares outstanding value for {ticker}.")
            except Exception as e:
                print(f"[ERROR] Error analyzing shares outstanding for {ticker}: {e}")
        else:
            print(f"[WARN] No pre-Item 1 text extracted for {ticker}. Skipping shares outstanding analysis.")
        
        # Perform business analysis using the chosen Item1 text (if available)
        business_analysis_json = None
        if item1_text:
            try:
                business_analysis_json = analyze_business_section(item1_text)
            except Exception as e:
                print(f"[ERROR] Business analysis failed for {ticker}: {e}")
        else:
            print(f"[WARN] No Item 1 text available for business analysis for {ticker}.")
        
        competitor_list = parse_competitors(business_analysis_json)
        print(f"[INFO] Found {len(competitor_list)} competitor tickers for {ticker}: {competitor_list}")
        
        cleaned_html = remove_display_none_elements(html_data)
        try:
            all_tables = extract_tables_as_json(cleaned_html)
        except Exception as e:
            print(f"[ERROR] Table extraction failed for {ticker}: {e}")
            all_tables = []
        
        try:
            write_tables_to_html(all_tables, output_filename=f"{ticker}_extracted_tables.html")
        except Exception as e:
            print(f"[ERROR] Writing tables to HTML failed for {ticker}: {e}")
        
        analysis_response = None
        if all_tables:
            try:
                analysis_response = analyze_financial_tables(all_tables)
            except Exception as e:
                print(f"[ERROR] Could not analyze financial tables for {ticker}: {e}")
        if analysis_response is None:
            print(f"[ERROR] Could not retrieve financial analysis for {ticker}.")
            return {
                "ticker": ticker,
                "filing_date": filing_date,
                "business_analysis_json": business_analysis_json,
                "business_section_text": item1_text,
                "pre_item1_text": pre_item1_text,
                "shares_outstanding": shares_outstanding_value,
                "competitors": competitor_list,
                "financial_records": [],
                "metrics_results": {},
                "stock_info": {},
                "valuations_by_year": {},
                "market_cap_from_shares": None
            }
        
        financial_records = parse_financial_data(analysis_response)
        metrics_results = compute_ebitda_and_ratios(financial_records)
        
        # Prepare for per-year valuations: 
        # We need a historical share price for each year in metrics_results
        year_keys = sorted(metrics_results.keys())
        
        alpaca_api_key_id = os.getenv("ALPACA_API_KEY_ID")
        alpaca_api_secret_key = os.getenv("ALPACA_API_SECRET_KEY")
        
        # We'll fetch historical EOY share price for each year we have data for
        historical_prices = {}
        if year_keys:
            historical_prices = get_historical_share_prices_for_years(
                ticker,
                year_keys,
                alpaca_api_key_id,
                alpaca_api_secret_key
            )

        # Now compute valuations by year
        valuations_by_year = compute_company_valuations_by_year(
                {"metrics_results": metrics_results},
                share_price_map=historical_prices,
                shares_outstanding_str=shares_outstanding_value,
                stock_info=stock_data,         # ‑‑ new arg
                macro_data=macro_data               # ‑‑ new arg
        )

        # For "stock_info" we keep the current approach (latest real-time or recent data)
        try:
            stock_info = get_stock_info(
                ticker=ticker,
                api_key_id=alpaca_api_key_id,
                api_secret_key=alpaca_api_secret_key,
                revenue=None,
                revenue_unit=None,
                eps=None,
                eps_unit=None,
                net_income=None,
                net_income_unit=None
            )
        except Exception as e:
            print(f"[ERROR] Could not retrieve stock info for {ticker}: {e}")
            stock_info = {}
        try:
            yql = f"https://query2.finance.yahoo.com/v10/finance/quoteSummary/{ticker}?modules=defaultKeyStatistics"
            beta_raw = requests.get(yql, timeout=15).json()["quoteSummary"]["result"][0]["defaultKeyStatistics"]["beta"]["raw"]
            stock_info["beta"] = beta_raw
        except Exception:
            stock_info["beta"] = None
        # For convenience, also compute "market_cap_from_shares" using the *latest* price
        market_cap_from_shares = None
        if shares_outstanding_value:
            try:
                shares_int = int(re.sub(r"[^\d]", "", shares_outstanding_value))
                stock_price = stock_info.get("most_recent_price")
                if stock_price is not None:
                    market_cap_from_shares = shares_int * stock_price
                    print(f"[INFO] Computed market cap from shares for {ticker}: {market_cap_from_shares}")
                else:
                    print(f"[WARN] Stock price not available for {ticker} to compute market cap from shares.")
            except Exception as e:
                print(f"[ERROR] Failed to compute market cap from shares for {ticker}: {e}")
        
        # --- Build and return the final dictionary ---
        return {
            "ticker": ticker,
            "filing_date": filing_date,
            "business_analysis_json": business_analysis_json,
            "business_section_text": item1_text,
            "pre_item1_text": pre_item1_text,
            "shares_outstanding": shares_outstanding_value,
            "competitors": competitor_list,
            "financial_records": financial_records,
            "metrics_results": metrics_results,
            "stock_info": stock_info,
            # The new multi-year valuations:
            "valuations_by_year": valuations_by_year,
            "market_cap_from_shares": market_cap_from_shares
        }
    
    except Exception as e:
        print(f"[ERROR] Exception in process_company({ticker}): {e}")
        return {
            "ticker": ticker,
            "filing_date": "N/A",
            "business_analysis_json": None,
            "business_section_text": None,
            "pre_item1_text": None,
            "shares_outstanding": None,
            "competitors": [],
            "financial_records": [],
            "metrics_results": {},
            "stock_info": {},
            "valuations_by_year": {},
            "market_cap_from_shares": None
        }

def extract_business_text_from_analysis(json_response):
    """
    Safely extract the business description/model/scope text from
    the LLM response. Returns a dict with key 'content' for the raw text.
    """
    if not json_response:
        return {"content": "No business analysis available."}
    try:
        return {
            "content": json_response["choices"][0]["message"]["content"]
        }
    except (KeyError, IndexError, TypeError) as e:
        print(f"[ERROR] Could not extract business text from analysis: {e}")
        return {"content": "Parsing error - see logs."}


def print_metrics_results(metrics_results):
    """
    Print all detailed metrics information from the table processing.
    """
    for year in sorted(metrics_results.keys()):
        data = metrics_results[year]
        print(f"\n==== Year: {year} ====")
        print("  -- Reported Attributes --")
        all_attrs = data.get("AllAttributes", {})
        for attr_name, attr_dict in sorted(all_attrs.items()):
            val = attr_dict.get("value")
            unit = attr_dict.get("unit") or ""
            if val is None:
                print(f"{attr_name}: NA")
            else:
                print(f"{attr_name}: {val:,.2f} {unit}".strip())

        ebitda = data.get("EBITDA", {})
        e_val = ebitda.get("value")
        e_unit = ebitda.get("unit") or ""
        if e_val is None:
            print("  EBITDA: NA")
        else:
            print(f"  EBITDA: {e_val:,.2f} {e_unit}".strip())

        te_rev = data.get("TotalExpenses/Revenue", {})
        te_inc = data.get("TotalExpenses/NetIncome", {})

        if te_rev.get("value") is None:
            print("  (Total Expenses / Revenue): NA")
        else:
            print(f"  (Total Expenses / Revenue): {te_rev['value']:.2f} {te_rev.get('unit','(ratio)')}")
        if te_inc.get("value") is None:
            print("  (Total Expenses / Net Income): NA")
        else:
            print(f"  (Total Expenses / Net Income): {te_inc['value']:.2f} {te_inc.get('unit','(ratio)')}")

        expense_ratios = data.get("ExpenseRatios", {})
        if expense_ratios:
            print("  Expense Ratios vs Revenue & Net Income:")
            for expense_name, ratio_info in sorted(expense_ratios.items()):
                exp_val = ratio_info.get("value")
                exp_unit = ratio_info.get("unit") or ""
                exp_val_str = "NA" if exp_val is None else f"{exp_val:,.2f}"
                er_rev = ratio_info.get("Expense/Revenue", {})
                er_rev_val = er_rev.get("value")
                er_rev_unit = er_rev.get("unit") or ""
                er_rev_str = "NA" if er_rev_val is None else f"{er_rev_val:.2f} {er_rev_unit}"
                er_inc = ratio_info.get("Expense/NetIncome", {})
                er_inc_val = er_inc.get("value")
                er_inc_unit = er_inc.get("unit") or ""
                er_inc_str = "NA" if er_inc_val is None else f"{er_inc_val:.2f} {er_inc_unit}"
                print(f"    {expense_name}: {exp_val_str} {exp_unit} | (Exp/Rev)={er_rev_str}, (Exp/Income)={er_inc_str}")


def print_company_valuations(valuations):
    """
    Print the computed valuation metrics (single dictionary).
    """
    print("\n========== VALUATIONS ==========")
    if not valuations:
        print("No valuations available.")
        return
    for key, value in valuations.items():
        print(f"{key}: {value}")


def compute_average_and_median(across_companies):
    """
    Compute the average and median across multiple companies' metrics_results.
    """
    aggregator = {}
    for company_metrics in across_companies:
        for year, data in company_metrics.items():
            if year not in aggregator:
                aggregator[year] = {
                    "EBITDA": [],
                    "TotalExpenses/Revenue": [],
                    "TotalExpenses/NetIncome": [],
                    "ExpenseRatios": {}
                }
            e_val = data.get("EBITDA", {}).get("value")
            if e_val is not None:
                aggregator[year]["EBITDA"].append(e_val)
            te_rev = data.get("TotalExpenses/Revenue", {}).get("value")
            if te_rev is not None:
                aggregator[year]["TotalExpenses/Revenue"].append(te_rev)
            te_inc = data.get("TotalExpenses/NetIncome", {}).get("value")
            if te_inc is not None:
                aggregator[year]["TotalExpenses/NetIncome"].append(te_inc)
            exp_ratios = data.get("ExpenseRatios", {})
            for exp_name, ratio_info in exp_ratios.items():
                if exp_name not in aggregator[year]["ExpenseRatios"]:
                    aggregator[year]["ExpenseRatios"][exp_name] = {
                        "Expense/Revenue": [],
                        "Expense/NetIncome": []
                    }
                r_rev_val = ratio_info.get("Expense/Revenue", {}).get("value")
                if r_rev_val is not None:
                    aggregator[year]["ExpenseRatios"][exp_name]["Expense/Revenue"].append(r_rev_val)
                r_inc_val = ratio_info.get("Expense/NetIncome", {}).get("value")
                if r_inc_val is not None:
                    aggregator[year]["ExpenseRatios"][exp_name]["Expense/NetIncome"].append(r_inc_val)
    results = {}
    for year, dict_vals in aggregator.items():
        results[year] = {}
        for metric_name in ["EBITDA", "TotalExpenses/Revenue", "TotalExpenses/NetIncome"]:
            arr = dict_vals[metric_name]
            if arr:
                avg_val = sum(arr) / len(arr)
                med_val = statistics.median(arr)
                results[year][metric_name] = {
                    "average": avg_val,
                    "median": med_val,
                    "count": len(arr)
                }
            else:
                results[year][metric_name] = {
                    "average": None,
                    "median": None,
                    "count": 0
                }
        results[year]["ExpenseRatios"] = {}
        for exp_name, ratio_lists in dict_vals["ExpenseRatios"].items():
            sub_dict = {}
            for ratio_key, values_list in ratio_lists.items():
                if values_list:
                    avg_r = sum(values_list) / len(values_list)
                    med_r = statistics.median(values_list)
                    sub_dict[ratio_key] = {
                        "average": avg_r,
                        "median": med_r,
                        "count": len(values_list)
                    }
                else:
                    sub_dict[ratio_key] = {
                        "average": None,
                        "median": None,
                        "count": 0
                    }
            results[year]["ExpenseRatios"][exp_name] = sub_dict
    return results


def print_competitor_aggregate(aggregated_competitor_stats):
    print("\n========== AVERAGE / MEDIAN METRICS ACROSS COMPETITORS ==========")
    for year, metric_data in sorted(aggregated_competitor_stats.items()):
        print(f"\nYEAR: {year}")
        for metric_name in ["EBITDA", "TotalExpenses/Revenue", "TotalExpenses/NetIncome"]:
            info_dict = metric_data.get(metric_name, {})
            avg_val = info_dict.get("average")
            med_val = info_dict.get("median")
            count = info_dict.get("count", 0)
            def f(n):
                return f"{n:.2f}" if n is not None else "N/A"
            print(f"  {metric_name} -> Average: {f(avg_val)}, Median: {f(med_val)}, Count: {count}")
        exp_r = metric_data.get("ExpenseRatios", {})
        if exp_r:
            print("  --- Sub-Expense Ratios (Avg & Median) ---")
            for exp_line, ratio_vals in sorted(exp_r.items()):
                rev_info = ratio_vals.get("Expense/Revenue", {})
                inc_info = ratio_vals.get("Expense/NetIncome", {})
                ravg = rev_info.get("average")
                rmed = rev_info.get("median")
                rcount = rev_info.get("count", 0)
                iavg = inc_info.get("average")
                imed = inc_info.get("median")
                icount = inc_info.get("count", 0)
                def f2(x):
                    return f"{x:.2f}" if x is not None else "N/A"
                print(f"    {exp_line}:")
                print(f"      (Expense/Revenue) -> Avg: {f2(ravg)}, Median: {f2(rmed)}, Count: {rcount}")
                print(f"      (Expense/NetIncome) -> Avg: {f2(iavg)}, Median: {f2(imed)}, Count: {icount}")


def print_stock_data(info):
    """
    Print all standard & extended stock data, including share_count, marketcap, P/S, P/E.
    """
    if not info:
        print("No stock data available.")
        return

    def fmt_or_na(x, decimals=2, is_percent=False):
        if x is None:
            return "N/A"
        try:
            if is_percent:
                return f"{x:.{decimals}f}%"
            else:
                return f"{x:.{decimals}f}"
        except:
            return "N/A"

    print("Stock Data:")
    print(f"  Most Recent Price: {fmt_or_na(info.get('most_recent_price'))}")
    print(f"  Year Open: {fmt_or_na(info.get('year_open'))}")
    print(f"  Year High: {fmt_or_na(info.get('year_high'))}")
    print(f"  Year Low: {fmt_or_na(info.get('year_low'))}")
    print(f"  LTM Stock Price Percentile: {fmt_or_na(info.get('ltm_percentile'), is_percent=True)}")
    print(f"  LTM Return: {fmt_or_na(info.get('ltm_return'), is_percent=True)}")
    print(f"  1-Month Return: {fmt_or_na(info.get('one_month_return'), is_percent=True)}")
    print(f"  3-Month Return: {fmt_or_na(info.get('three_month_return'), is_percent=True)}")

    share_count = info.get("share_count")
    share_count_unit = info.get("share_count_unit") or ""
    marketcap = info.get("marketcap")
    marketcap_unit = info.get("marketcap_unit") or ""
    p_s = info.get("p_s_ratio")
    p_s_unit = info.get("p_s_ratio_unit") or ""
    p_e = info.get("p_e_ratio")
    p_e_unit = info.get("p_e_ratio_unit") or ""

    if any(x is not None for x in [share_count, marketcap, p_s, p_e]):
        print("  -- Extended Financial Ratios --")
        print(f"    Share Count: {fmt_or_na(share_count)} {share_count_unit}")
        print(f"    Market Cap: {fmt_or_na(marketcap)} {marketcap_unit}")
        print(f"    P/S Ratio: {fmt_or_na(p_s)} {p_s_unit}")
        print(f"    P/E Ratio: {fmt_or_na(p_e)} {p_e_unit}")


def compute_average_and_median_stock(companies_data):
    """
    Compute average & median across all companies for LTM return, 1/3 month returns, etc.
    """
    aggregator = {
        "ltm_return": [],
        "one_month_return": [],
        "three_month_return": [],
        "ltm_percentile": []
    }
    for c_data in companies_data:
        s_info = c_data.get("stock_info", {})
        if not s_info:
            continue
        if s_info.get("ltm_return") is not None:
            aggregator["ltm_return"].append(s_info["ltm_return"])
        if s_info.get("one_month_return") is not None:
            aggregator["one_month_return"].append(s_info["one_month_return"])
        if s_info.get("three_month_return") is not None:
            aggregator["three_month_return"].append(s_info["three_month_return"])
        if s_info.get("ltm_percentile") is not None:
            aggregator["ltm_percentile"].append(s_info["ltm_percentile"])
    results = {}
    for key, values in aggregator.items():
        if values:
            avg_val = sum(values) / len(values)
            med_val = statistics.median(values)
            results[key] = {
                "average": avg_val,
                "median": med_val,
                "count": len(values)
            }
        else:
            results[key] = {
                "average": None,
                "median": None,
                "count": 0
            }
    return results


def print_stock_aggregates(aggregated_stock_data):
    print("\n==== AVERAGE / MEDIAN STOCK DATA ACROSS ALL COMPANIES ====")
    fields_order = [
        ("ltm_return", "LTM Return (%)"),
        ("one_month_return", "1-Month Return (%)"),
        ("three_month_return", "3-Month Return (%)"),
        ("ltm_percentile", "LTM Stock Price Percentile")
    ]
    def f2(n):
        return f"{n:.2f}" if n is not None else "N/A"
    for field, label in fields_order:
        data = aggregated_stock_data.get(field, {})
        avg_v = data.get("average")
        med_v = data.get("median")
        count = data.get("count", 0)
        print(f"{label} -> Average: {f2(avg_v)}, Median: {f2(med_v)}, Count: {count}")

def save_markdown_report(markdown_text, output_filename="report.md"):
    """
    Saves Markdown text as a .md report file.
    Uses simple print statements for error logging.
    """
    try:
        with open(output_filename, "w", encoding="utf-8") as f:
            f.write(markdown_text)
        print(f"[INFO] Markdown report generated: {output_filename}")
    except Exception as io_err:
        print(f"[ERROR] Could not save Markdown file: {io_err}")

# --- 1) rating ------------------------------------------------
_RATING_REGEX = re.compile(
    r"\b(STRONG\s+BUY|BUY|OUTPERFORM|OVERWEIGHT|HOLD|NEUTRAL|SELL|UNDERPERFORM|UNDERWEIGHT)\b",
    re.I,
)

def parse_rating(text: str) -> Optional[str]:
    """
    Scan `text` for a standard sell‑/buy‑side rating.
    Returns it capitalised (e.g. 'Buy', 'Hold', 'Sell') or None if not found.
    """
    if not text:
        return None
    m = _RATING_REGEX.search(text)
    return m.group(1).title() if m else None


def extract_novel_insight(text: str) -> Optional[str]:
    """
    Return the ≤75‑word Novel Insight, no matter whether it appears

        • on the same line as the header, e.g.
              "**3. Novel Insight**: …"
        • or on the following line, e.g.
              "## 3. Novel Insight"
              "Alphabet initiated …"

    Handles markdown bullets, #‑headers, bold/italics, list numbers, etc.
    """
    if not text:
        return None

    # ---------- 1) single‑line cases (fast path) ----------
    m = re.search(r"Novel\s+Insight\s*[:\-]\s*(.+)", text, re.I)
    if m:
        return m.group(1).strip()

    # ---------- 2) header on one line, content on next ----------
    lines = text.splitlines()
    for i, raw in enumerate(lines):
        # strip markdown flair for the header check
        header = re.sub(r"[#>*_\-\s]+", " ", raw).strip().lower()
        if "novel insight" not in header:
            continue

        # (a) insight on *same* line but after the wording
        after_hdr = re.split(r"Novel\s+Insight", raw, flags=re.I)[1]
        after_hdr = re.sub(r"^[\s:–\-]*", "", after_hdr)
        if after_hdr.strip():
            insight = after_hdr.strip()
        else:
            # (b) insight is on the *next* non‑blank line
            insight = ""
            for nxt in lines[i + 1 :]:
                nxt = nxt.strip()
                if nxt:                     # first non‑empty
                    # drop bullets / list numbers like "‑ " or "1. "
                    nxt = re.sub(r"^\s*([-*]|\d+\.)\s*", "", nxt)
                    insight = nxt
                    break

        if insight:
            # keep only the first paragraph, cap at 75 words
            insight = re.split(r"\n{2,}|\r", insight)[0].strip()
            words = insight.split()
            if len(words) > 75:
                insight = " ".join(words[:75])
            return insight

    return None

# --- 3) thesis sentence --------------------------------------
def _extract_thesis_sentence(text: str) -> Optional[str]:
    """
    Best‑effort grab of the one‑sentence investment thesis.
    Priority:
      1) Line starting 'Investment Thesis:' / 'Thesis:'
      2) '**Investment Thesis**' header
      3) First non‑empty line that isn't rating / insight
    """
    if not text:
        return None

    m = re.search(r"(?:Investment\s+Thesis|Thesis)\s*[:\-]\s*(.+)", text, re.I)
    if m:
        return m.group(1).strip()

    m = re.search(r"\*\*Investment\s+Thesis\*\*\s*(.+)", text, re.I)
    if m:
        return m.group(1).strip()

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if _RATING_REGEX.search(line):
            continue
        if line.lower().startswith("novel insight"):
            continue
        if re.match(r"\d\.", line):
            line = re.sub(r"^\d\.\s*", "", line)
        return line
    return None


# --- 4) convenience wrapper ----------------------------------
def parse_(
    thesis_response: Union[str, Dict[str, Any]]
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Accepts either raw text or the JSON response from the API.
    Returns (thesis_sentence, rating, novel_insight).
    """
    if isinstance(thesis_response, str):
        text = thesis_response
    else:  # assume JSON layout from hyperbolic.xyz
        try:
            text = thesis_response["choices"][0]["message"]["content"]
        except (TypeError, KeyError, IndexError):
            text = ""

    thesis  = _extract_thesis_sentence(text)
    rating  = parse_rating(text)
    insight = extract_novel_insight(text)
    return thesis, rating, insight


def main():
    # Token for the specialized LLM endpoint
    r1_bearer_token = os.getenv("OPENAI_API_KEY")
    if not r1_bearer_token:
        print("[WARNING] OPENAI_API_KEY is not set; LLM calls may fail.")
    # Capture console output
    console_output_buffer = io.StringIO()
    original_stdout = sys.stdout
    macro_results = get_macro_metrics()  # from get_macro.py
    # Convert to string (or refine as needed for the prompt)
    macro_output_str = json.dumps(macro_results, indent=2)
    fred_metrics  = macro_results.get("fred_metrics", {})
    markov_info   = macro_results.get("markov_info", {})

    # Basic sanity check
    if not fred_metrics:
        print("[WARNING] fred_metrics is empty – LLM prompt will be thin.")

    print("[INFO] Calling LLM to generate Macro Environment section…")
    macroeconomic_writeup = generate_macro_environment_section(
        macro_data=macro_results,
        markov_info=markov_info,
        auth_token=r1_bearer_token,
    )

    # Pretty‑print model answer (if any)

    try:
        class DualWriter:
            def write(self, text):
                original_stdout.write(text)
                console_output_buffer.write(text)
            def flush(self):
                original_stdout.flush()
                console_output_buffer.flush()

        sys.stdout = DualWriter()

        alpaca_api_key_id = os.getenv("ALPACA_API_KEY_ID")
        alpaca_api_secret_key = os.getenv("ALPACA_API_SECRET_KEY")

        primary_ticker = "GOOG"
        stock_info_primary = {}
        try:
            stock_info_primary = get_stock_info(
                ticker=primary_ticker,
                api_key_id=alpaca_api_key_id,
                api_secret_key=alpaca_api_secret_key,
                revenue=revenue_val,
                revenue_unit=revenue_unit,
                eps=eps_val,
                eps_unit=eps_unit,
                net_income=net_income_val,
                net_income_unit=net_income_unit
            )
        except Exception as e:
            print(f"[ERROR] Could not retrieve stock info for {primary_ticker}: {e}")
        
        
        primary_company_data = process_company(primary_ticker, stock_info_primary, macro_results)

        #------------------ Pull data for extended stock info (not strictly needed for valuations_by_year) ------------------
        revenue_val = None
        revenue_unit = None
        eps_val = None
        eps_unit = None
        net_income_val = None
        net_income_unit = None

        year_keys = sorted(primary_company_data["metrics_results"].keys())
        if year_keys:
            latest_year = year_keys[-1]
            data_latest = primary_company_data["metrics_results"][latest_year]
            all_attrs_latest = data_latest.get("AllAttributes", {})
            if "Revenue" in all_attrs_latest:
                revenue_val = all_attrs_latest["Revenue"].get("value")
                revenue_unit = all_attrs_latest["Revenue"].get("unit")
            if "EPS" in all_attrs_latest:
                eps_val = all_attrs_latest["EPS"].get("value")
                eps_unit = all_attrs_latest["EPS"].get("unit")
            if "Net Income" in all_attrs_latest:
                net_income_val = all_attrs_latest["Net Income"].get("value")
                net_income_unit = all_attrs_latest["Net Income"].get("unit")

        primary_company_data["stock_info"] = stock_info_primary

        #------------------ Print the standard console info about business & metrics ------------------
        biz_info = extract_business_text_from_analysis(primary_company_data["business_analysis_json"])
        print("\n========== BUSINESS DESCRIPTION / MODEL / SCOPE ==========")
        print(biz_info["content"])
        print(f"\nFiling Date for {primary_ticker}: {primary_company_data.get('filing_date', 'N/A')}")

        print(f"\n========== CURRENT STOCK DATA FOR: {primary_ticker} ==========")
        print_stock_data(stock_info_primary)

        print(f"\n========== BUSINESS METRICS FOR: {primary_ticker} ==========")
        print_metrics_results(primary_company_data["metrics_results"])

        #--- Print all valuations_by_year ---
        print("\n========== VALUATIONS BY YEAR FOR PRIMARY COMPANY ==========")
        vdict_by_year = primary_company_data.get("valuations_by_year", {})
        if not vdict_by_year:
            print("No valuations_by_year available.")
        else:
            for yr in sorted(vdict_by_year.keys()):
                print(f"\n--- Year: {yr} ---")
                for k, v in vdict_by_year[yr].items():
                    print(f"  {k}: {v}")

        # Competitors
        competitors = primary_company_data["competitors"]
        print(f"\n========== COMPETITORS FOR {primary_ticker}: ==========")
        print(competitors)

        # Process competitors
        competitor_datasets = []
        for comp_ticker in competitors:
            try:
                comp_data = process_company(comp_ticker, stock_info_primary, macro_results)
                # For "stock_info" with some extended data:
                c_revenue_val = None
                c_revenue_unit = None
                c_eps_val = None
                c_eps_unit = None
                c_inc_val = None
                c_inc_unit = None

                cy_keys = sorted(comp_data["metrics_results"].keys())
                if cy_keys:
                    last_y_c = cy_keys[-1]
                    c_data_latest = comp_data["metrics_results"][last_y_c]
                    c_attrs_latest = c_data_latest.get("AllAttributes", {})
                    if "Revenue" in c_attrs_latest:
                        c_revenue_val = c_attrs_latest["Revenue"].get("value")
                        c_revenue_unit = c_attrs_latest["Revenue"].get("unit")
                    if "EPS" in c_attrs_latest:
                        c_eps_val = c_attrs_latest["EPS"].get("value")
                        c_eps_unit = c_attrs_latest["EPS"].get("unit")
                    if "Net Income" in c_attrs_latest:
                        c_inc_val = c_attrs_latest["Net Income"].get("value")
                        c_inc_unit = c_attrs_latest["Net Income"].get("unit")

                try:
                    comp_stock_info = get_stock_info(
                        ticker=comp_ticker,
                        api_key_id=alpaca_api_key_id,
                        api_secret_key=alpaca_api_secret_key,
                        revenue=c_revenue_val,
                        revenue_unit=c_revenue_unit,
                        eps=c_eps_val,
                        eps_unit=c_eps_unit,
                        net_income=c_inc_val,
                        net_income_unit=c_inc_unit
                    )
                except Exception as exc:
                    print(f"[ERROR] Could not retrieve stock info for {comp_ticker}: {exc}")
                    comp_stock_info = {}

                comp_data["stock_info"] = comp_stock_info
                competitor_datasets.append(comp_data)

            except Exception as e:
                print(f"[ERROR] Could not fully process competitor {comp_ticker}. Exception: {e}")
                continue

        print("\n========== COMPETITOR DESCRIPTIONS AND METRICS ==========")
        for comp_data in competitor_datasets:
            comp_biz_info = extract_business_text_from_analysis(comp_data["business_analysis_json"])
            print(f"\n--- Competitor Ticker: {comp_data['ticker']} ---")
            print(f"Filing Date: {comp_data.get('filing_date', 'N/A')}")
            print("[Business Info]")
            print(comp_biz_info["content"])
            print("\n[Stock Data]")
            print_stock_data(comp_data["stock_info"])
            print("\n[Metrics]")
            print_metrics_results(comp_data["metrics_results"])
            print("\n[Valuations by Year]")
            vdict_by_year_comp = comp_data.get("valuations_by_year", {})
            if not vdict_by_year_comp:
                print("No valuations_by_year available.")
            else:
                for yr in sorted(vdict_by_year_comp.keys()):
                    print(f"  Year: {yr}")
                    for k, v in vdict_by_year_comp[yr].items():
                        print(f"    {k}: {v}")

        # Aggregated competitor metrics
        all_competitors_metrics = [c["metrics_results"] for c in competitor_datasets]
        aggregated_competitor_stats = compute_average_and_median(all_competitors_metrics)
        print_competitor_aggregate(aggregated_competitor_stats)

        # Stock aggregator
        all_company_data = [primary_company_data] + competitor_datasets
        aggregated_stock_data = compute_average_and_median_stock(all_company_data)
        print_stock_aggregates(aggregated_stock_data)

        #------------------ Add SPY as a standard market feature ------------------
        try:
            spy_info = get_stock_info(
                ticker='SPY',
                api_key_id=alpaca_api_key_id,
                api_secret_key=alpaca_api_secret_key
            )
            print(f"\n========== CURRENT STOCK DATA FOR: SPY ==========")
            print_stock_data(spy_info)
        except Exception as e:
            print(f"[ERROR] Could not retrieve SPY data: {e}")

    finally:
        sys.stdout = original_stdout

    #=====================================================
    # Filter out warnings, etc. from the console output
    #=====================================================
    full_script_output = console_output_buffer.getvalue()

    def should_filter(line):
        line_lower = line.lower()
        if "[info]" in line_lower or "[error]" in line_lower or "[warn]" in line_lower:
            return True
        if line_lower.startswith("--- processing company"):
            return True
        return False
    FORCE_RATING = "Strong Sell" #os.getenv("FORCE_RATING")          # e.g. "Hold" to override
    filtered_lines = [ln for ln in full_script_output.splitlines() if not should_filter(ln)]
    filtered_output = "\n".join(filtered_lines)

    #=====================================================
    # Retrieve macroeconomic data
    #=====================================================
    
    thinking_marker = "</think>"
    if "choices" in macroeconomic_writeup:
        content = macroeconomic_writeup["choices"][0].get("message", {}).get("content", "")
    split_macro = content.split(thinking_marker, 1)
    r1_macro = split_macro[1].strip() if len(split_macro) > 1 else split_macro.strip()
    thesis_payload = {
        "ticker": primary_ticker,
        "script_output": filtered_output,
        "macro_data": r1_macro,
        "force_rating": None
    }
    thesis_response = call_r1_api(
        generate_thesis_and_insight,**thesis_payload, auth_token=r1_bearer_token)

    thesis_text   = thesis_response["choices"][0]["message"]["content"]
         # e.g. "Buy / Hold / Sell"

    # -- Parse the raw_r1_text (Sections 1-5) --
    split_novel = thesis_text.split(thinking_marker, 1)
    r1_thesis = split_novel[1].strip() if len(split_novel) > 1 else split_novel.strip()
    novel_insight = extract_novel_insight(r1_thesis)
    rating        = parse_rating(r1_thesis)   
    print(rating)
    print(novel_insight)   # one‑liner or short paragraph
    print(thesis_response)

    MAX_RETRIES  = 2
    ACCEPTABLE_RATINGS = {}         # configurable
    FORCE_OUTPUT = "1"

    for attempt in range(MAX_RETRIES+1):

        thesis, rating, insight = parse_(r1_thesis)

        # user flag to *always* keep going
        if FORCE_OUTPUT == "1":
            break

        # if the rating is neutral/hold and user didn't force one → exit early
        if rating not in ACCEPTABLE_RATINGS:
            if attempt < MAX_RETRIES:
                print(f"[WARN] Thesis came back {rating}.  Retrying ({attempt+1})...")
                sys.exit(0)
            else:
                print("[INFO] Exiting early – thesis not compelling.")
                sys.exit(0)
        break    # good thesis → continue pipeline

    # Retrieve section 1 text from the 10-K (if it's stored in the data structure)
    sec_10k_section_1 = primary_company_data.get("business_section_text", "No Section 1 text found.")

    item5_data = get_all_item5_data(primary_ticker)
    def14a_data = get_governance_data(primary_ticker)
    form4_data = get_latest_form4_trades(primary_ticker)
    form4_text  = json.dumps(form4_data, indent=2)

    r1_governance = call_r1_api(
        generate_management_and_governance_section,
        ticker=primary_ticker,
        filing_8k=item5_data,
        def_14a_filing=def14a_data,
        form_4_filing=form4_text,
        auth_token=r1_bearer_token,
        thesis = r1_thesis,
        novel_insight = novel_insight
    )

    raw_r1_governance = ""
    if "error" in r1_governance:
        raw_r1_governance = f"Error generating report: {r1_governance['error']}"
    else:
        try:
            raw_r1_governance = r1_governance["choices"][0]["message"]["content"]
            print(raw_r1_governance)
        except:
            raw_r1_governance = json.dumps(r1_governance, indent=2)
            print(raw_r1_governance)

    #=====================================================
    # Generate final R1 Model analysis (Sections 1-5)
    #=====================================================
    ltm_percentile = 50.0
    if (
        primary_company_data.get("stock_info") and
        primary_company_data["stock_info"].get("ltm_percentile") is not None
    ):
        ltm_percentile = primary_company_data["stock_info"]["ltm_percentile"]

    r1_result = call_r1_api(
        generate_investment_report,
        ticker=primary_ticker,
        ltm_percentile=ltm_percentile,
        script_output=filtered_output,
        auth_token=r1_bearer_token,
        thesis = r1_thesis,
        novel_insight = novel_insight
    )

    raw_r1_text = ""
    if "error" in r1_result:
        raw_r1_text = f"Error generating report: {r1_result['error']}"
    else:
        try:
            raw_r1_text = r1_result["choices"][0]["message"]["content"]
            print(raw_r1_text)
        except:
            raw_r1_text = json.dumps(r1_result, indent=2)
            print(raw_r1_text)
    #=====================================================
    # Generate Industry & Competitive Analysis (New Query)
    #=====================================================
    industry_competitive_result = call_r1_api(
        generate_industry_and_competitive_section,
        ticker=primary_ticker,
        script_output=filtered_output,
        macro_data=r1_macro,
        auth_token=r1_bearer_token, 
        thesis = r1_thesis,
        novel_insight = novel_insight
    )

    if "error" in industry_competitive_result:
        raw_industry_text = f"Error generating Industry & Competitive Analysis: {industry_competitive_result['error']}"
    else:
        try:
            raw_industry_text = industry_competitive_result["choices"][0]["message"]["content"]
        except:
            # If there's an unexpected response format, dump the entire JSON for debugging
            raw_industry_text = json.dumps(industry_competitive_result, indent=2)

    # Print out the result (similar to how Valuation and Risks & Catalysts are printed)
    print("\n========== INDUSTRY & COMPETITIVE ANALYSIS OUTPUT ==========")
    print(raw_industry_text)
    #=====================================================
    # Generate Section 6: Valuation
    #=====================================================
    valuation_result = call_r1_api(
        generate_valuation_section,
        ticker=primary_ticker,
        script_output=filtered_output,
        auth_token=r1_bearer_token,
        thesis = r1_thesis,
        novel_insight = novel_insight
    )

    if "error" in valuation_result:
        raw_valuation_text = f"Error generating valuation report: {valuation_result['error']}"
    else:
        try:
            raw_valuation_text = valuation_result["choices"][0]["message"]["content"]
        except:
            raw_valuation_text = json.dumps(valuation_result, indent=2)

    print("\n========== VALUATION SECTION OUTPUT ==========")
    print(raw_valuation_text)

    #=====================================================
    # Generate Section 7: Investment Risks & Catalysts
    #=====================================================
    risks_catalysts_result = call_r1_api(
        generate_risks_and_catalysts_section,
        ticker=primary_ticker,
        script_output=filtered_output,
        macro_data=r1_macro,
        sec_10k_section_1=sec_10k_section_1,
        auth_token=r1_bearer_token,
        thesis = r1_thesis,
        novel_insight = novel_insight
    )

    if "error" in risks_catalysts_result:
        raw_risks_and_catalysts_text = f"Error generating Risks & Catalysts: {risks_catalysts_result['error']}"
    else:
        try:
            raw_risks_and_catalysts_text = risks_catalysts_result["choices"][0]["message"]["content"]
        except:
            raw_risks_and_catalysts_text = json.dumps(risks_catalysts_result, indent=2)

    print("\n========== RISKS & CATALYSTS SECTION OUTPUT ==========")
    print(raw_risks_and_catalysts_text)

    five_forces_result = call_r1_api(
        generate_porters_five_forces_analysis,
        ticker=primary_ticker,
        script_output=filtered_output,
        macro_data=r1_macro,
        auth_token=r1_bearer_token, 
        thesis = r1_thesis,
        novel_insight = novel_insight
    )

    if "error" in five_forces_result:
        raw_forces_text = f"Error generating valuation report: {five_forces_result['error']}"
    else:
        try:
            raw_forces_text = five_forces_result["choices"][0]["message"]["content"]
        except:
            raw_forces_text = json.dumps(five_forces_result, indent=2)
    #=====================================================
    # Parse out <thinking> token from R1 text
    #=====================================================
    thinking_marker = "</think>"

    # -- Parse the raw_r1_text (Sections 1-5) --
    split_parts = raw_r1_text.split(thinking_marker, 1)
    r1_public_writeup = split_parts[1].strip() if len(split_parts) > 1 else raw_r1_text.strip()
    r1_thoughts = split_parts[0].strip() if len(split_parts) > 1 else ""

    # -- Parse the Valuation text (Section 6) --
    split_val = raw_valuation_text.split(thinking_marker, 1)
    r1_val = split_val[1].strip() if len(split_val) > 1 else raw_valuation_text.strip()
    r1_thoughts_val = split_val[0].strip() if len(split_val) > 1 else ""

    # -- Parse the Risks & Catalysts text (Section 7) --
    split_risks = raw_risks_and_catalysts_text.split(thinking_marker, 1)
    r1_risks = split_risks[1].strip() if len(split_risks) > 1 else raw_risks_and_catalysts_text.strip()
    r1_thoughts_risks = split_risks[0].strip() if len(split_risks) > 1 else ""

    split_industry = raw_industry_text.split(thinking_marker, 1)
    r1_industry_public = split_industry[1].strip() if len(split_industry) > 1 else raw_industry_text.strip()
    r1_thoughts_industry = split_industry[0].strip() if len(split_industry) > 1 else ""

    split_governance = raw_r1_governance.split(thinking_marker, 1)
    r1_governance_public = split_governance[1].strip() if len(split_governance) > 1 else raw_r1_governance.strip()
    r1_governance_thoughts = split_governance[0].strip() if len(split_governance) > 1 else ""

    split_five_forces = raw_forces_text.split(thinking_marker, 1)
    r1_five = split_five_forces[1].strip() if len(split_five_forces) > 1 else raw_forces_text.strip()
    r1_thoughts_five = split_five_forces[0].strip() if len(split_five_forces) > 1 else ""

    #=====================================================
    # Our "business writeup" is the LLM's raw business_text
    #=====================================================
    extracted_biz_writeup = extract_business_text_from_analysis(
        primary_company_data["business_analysis_json"]
    )["content"]
    competitor_list = primary_company_data.get("competitors", [])

    #=====================================================
    # Build the final output
    #=====================================================
    final_markdown_parts = []
    final_markdown_parts.append("## Business Writeup\n")
    final_markdown_parts.append(extracted_biz_writeup)
    final_markdown_parts.append('## Management and Governance\n')
    final_markdown_parts.append(r1_governance_public)

    #=====================================================
    # Section 1-5: Analysis
    #=====================================================
    final_markdown_parts.append("\n## Porter's Five Forces Analysis\n")
    final_markdown_parts.append(r1_five)
    final_markdown_parts.append("\n## Industry & Competition\n")
    final_markdown_parts.append(r1_industry_public)
    final_markdown_parts.append("\n## Financials\n")
    final_markdown_parts.append(r1_public_writeup)

    #=====================================================
    # Section 6: Valuation
    #=====================================================
    final_markdown_parts.append("\n## Valuation\n")
    final_markdown_parts.append(r1_val)

    #=====================================================
    # Section 7: Risks and Catalysts
    #=====================================================
    final_markdown_parts.append("\n## Investment Risks and Catalysts)\n")
    final_markdown_parts.append(r1_risks)
    exec = call_r1_api(
        generate_executive_summary,
        ticker=primary_ticker,
        complete_report_text=final_markdown_parts,
        auth_token=r1_bearer_token,
        thesis = r1_thesis,
        novel_insight = novel_insight
    )
    raw_exec = exec["choices"][0]["message"]["content"]
    split_exec = raw_exec.split(thinking_marker, 1)
    r1_exec_public = split_exec[1].strip() if len(split_exec) > 1 else raw_exec.strip()
    r1_exec_thoughts = split_exec[0].strip() if len(split_exec) > 1 else ""
    # Prepend the Executive Summary string to the list of markdown parts
    final_markdown_parts = [r1_exec_public] + final_markdown_parts
    #=====================================================
    # Append all internal <thinking> tokens in the APPENDIX
    #=====================================================
    final_markdown_parts.append("\n## APPENDIX - Macroeconomic Environment\n")
    if r1_macro:
        final_markdown_parts.append(r1_macro)
    if r1_thoughts or r1_thoughts_val or r1_thoughts_risks:
        final_markdown_parts.append("\n## APPENDIX (R1 Thoughts)\n")
        if r1_thoughts:
            final_markdown_parts.append("\n Executive Summary thoughts")
            final_markdown_parts.append(r1_exec_thoughts)
            final_markdown_parts.append("\n--- Thoughts (Sections 1-5) ---\n")
            final_markdown_parts.append(r1_thoughts_five)
            final_markdown_parts.append(r1_governance_thoughts + '\n')
            final_markdown_parts.append(r1_thoughts)
        if r1_thoughts_val:
            final_markdown_parts.append("\n--- Thoughts (Section 6) ---\n")
            final_markdown_parts.append(r1_thoughts_val)
        if r1_thoughts_risks:
            final_markdown_parts.append("\n--- Thoughts (Section 7) ---\n")
            final_markdown_parts.append(r1_thoughts_risks)
    if r1_thoughts_industry:
        # If you already have an “APPENDIX (R1 Thoughts)” section created, you can insert it there:
        if "## APPENDIX (R1 Thoughts)" not in final_markdown_parts:
            final_markdown_parts.append("\n## APPENDIX (R1 Thoughts)\n")

        final_markdown_parts.append("\n--- Thoughts (Industry & Competitive Analysis) ---\n")
        final_markdown_parts.append(r1_thoughts_industry)

    #=====================================================
    # Full Script Output
    #=====================================================
    final_markdown_parts.append("\n## Full Script Output (Unedited)\n")
    final_markdown_parts.append(filtered_output)

    combined_report_md = "\n".join(final_markdown_parts)
    print(combined_report_md)

    save_markdown_report(combined_report_md, f"{primary_ticker}_report.md")


if __name__ == "__main__":
    if not os.environ.get("OPENAI_API_KEY"):
        print("Note: OPENAI_API_KEY environment variable is not set; GPT calls may fail if needed.")
    main()
