import os
import statistics
import requests
import json
import sys
from pathlib import Path
from typing import Optional, Tuple, Union, Dict, Any
import re
# ----------------------------------------------------------------------
# New or Updated Imports
# ----------------------------------------------------------------------
from datetime import date, timedelta, datetime
# Import the necessary functions from our modules
from .sec.tenk import (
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
from .tables.extract import (
    remove_display_none_elements,
    extract_tables_as_json,
    write_tables_to_html,
    analyze_financial_tables,
    parse_financial_data,
    compute_ebitda_and_ratios
)
from .market.prices import get_stock_info  # now including usage of revenue/eps/net_income
from .macro.data_markov import get_macro_metrics
from .sec.form8k import get_all_item5_data
from .sec.proxy import get_governance_data
from .sec.form4 import get_latest_form4_trades
from .env import load_env_file
from .plotting import render_charts_in_text
from .llm.compat import (
    extract_public_text_from_response,
    extract_text_and_thoughts_from_response,
    split_thinking_text,
)

# Import valuation functions from the new module
from .valuation.models import (
    calculate_dcf,
    calculate_ddm_constant,
    calculate_eva,
    relative_valuation,
    calculate_change_in_nwc,
    compute_enterprise_value,
    compute_wacc,
    _safe_pct,
    relative_multiple,
    scenario_analysis_eva
)

from .sec.shares import (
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
# LLM config
# ----------------------------------------------------------------------
OPENAI_BASE_URL = "https://api.openai.com/v1/chat/completions"
HYPERBOLIC_BASE_URL = "https://api.hyperbolic.xyz/v1/chat/completions"

def _resolve_llm_config() -> Tuple[str, str]:
    base_url = (
        os.getenv("LLM_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or os.getenv("HYPERBOLIC_BASE_URL")
        or OPENAI_BASE_URL
    )
    model = os.getenv("LLM_MODEL")
    if not model:
        if "openai.com" in base_url:
            model = os.getenv("OPENAI_MODEL")
        elif "hyperbolic" in base_url:
            model = os.getenv("HYPERBOLIC_MODEL")
        else:
            model = os.getenv("OPENAI_MODEL") or os.getenv("HYPERBOLIC_MODEL")
    if not model:
        raise RuntimeError(
            "LLM model is required. Set LLM_MODEL or provider-specific OPENAI_MODEL/HYPERBOLIC_MODEL."
        )
    return base_url, model

def _resolve_auth_token(base_url: str, warn_prefix: str) -> Optional[str]:
    if "openai.com" in base_url:
        return _get_env_or_warn("OPENAI_API_KEY", f"{warn_prefix} calls may fail.")
    return _get_env_or_warn("HYPERBOLIC_API_TOKEN", f"{warn_prefix} calls may fail.")

def _get_env_or_warn(name: str, warn_suffix: str) -> Optional[str]:
    value = os.getenv(name)
    if not value:
        print(f"[WARNING] {name} is not set; {warn_suffix}")
    return value

def _slug_model(model: str) -> str:
    if not model:
        return "unknown-model"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-")
    return slug or "unknown-model"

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
    if isinstance(resp, dict) and isinstance(resp.get("choices"), list):
        try:
            subset = {"choices": [resp.get("choices", [])[idx]]}
            content = extract_public_text_from_response(subset, default="")
            return content if content else default
        except Exception:
            pass
    content = extract_public_text_from_response(resp, default="")
    return content if content else default

# ----------------------------------------------------------------------
# 3.  Thinking marker handling
# ----------------------------------------------------------------------
_OSS_TOKEN_RE = re.compile(r"<\|[^>]+?\|>")


def _strip_control_tokens(text: str) -> str:
    if not text:
        return ""
    cleaned = text.replace("<|start|>assistant", "")
    return _OSS_TOKEN_RE.sub("", cleaned).strip()


def _split_oss_channels(text: str) -> Tuple[str, str]:
    """
    Extracts public and thought content from OSS-style channel tokens, if present.
    """
    if "<|channel|>" not in text:
        return "", ""
    pattern = re.compile(r"<\|channel\|>(analysis|final)<\|message\|>")
    segments = []
    current_type = None
    last_idx = 0
    for match in pattern.finditer(text):
        if current_type is not None:
            segments.append((current_type, text[last_idx:match.start()]))
        current_type = match.group(1)
        last_idx = match.end()
    if current_type is not None:
        segments.append((current_type, text[last_idx:]))

    finals = [_strip_control_tokens(seg) for kind, seg in segments if kind == "final"]
    analyses = [_strip_control_tokens(seg) for kind, seg in segments if kind == "analysis"]
    public = next((s for s in reversed(finals) if s), "")
    thoughts = "\n\n".join(s for s in analyses if s)
    return public, thoughts


def _split_json_payload(text: str) -> Tuple[str, str]:
    """
    Extracts public/thoughts from simple JSON wrappers if present.
    """
    candidate = text.strip()
    payload = None
    if candidate.startswith("{") and candidate.endswith("}"):
        try:
            payload = json.loads(candidate)
        except Exception:
            payload = None
    if payload is None:
        fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
        for block in fenced:
            try:
                payload = json.loads(block)
                break
            except Exception:
                payload = None
    if payload is None:
        return "", ""
    if not isinstance(payload, dict):
        return "", ""

    def _get_first_key(dct: dict, keys) -> str:
        for key in keys:
            val = dct.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return ""

    public = _get_first_key(payload, ["final", "answer", "response", "content", "output"])
    thoughts = _get_first_key(payload, ["analysis", "reasoning", "thoughts", "scratchpad"])
    if public or thoughts:
        return _strip_control_tokens(public), _strip_control_tokens(thoughts)
    return "", ""


def _extract_tag_blocks(text: str, tag: str) -> Tuple[str, ...]:
    pattern = re.compile(rf"<{tag}>(.*?)</{tag}>", re.IGNORECASE | re.DOTALL)
    return tuple(block.strip() for block in pattern.findall(text) if block.strip())


def _strip_tag_blocks(text: str, tags) -> str:
    cleaned = text
    for tag in tags:
        pattern = re.compile(rf"<{tag}>(.*?)</{tag}>", re.IGNORECASE | re.DOTALL)
        cleaned = pattern.sub("", cleaned)
    return cleaned


def _split_xml_tags(text: str) -> Tuple[str, str]:
    """
    Handles <think>...</think>, <analysis>...</analysis>, and <final>...</final> styles.
    """
    final_blocks = list(_extract_tag_blocks(text, "final"))
    analysis_blocks = list(_extract_tag_blocks(text, "think")) + list(_extract_tag_blocks(text, "analysis"))

    if not final_blocks and not analysis_blocks:
        return "", ""

    public = ""
    if final_blocks:
        public = _strip_control_tokens(final_blocks[-1])
    else:
        cleaned = _strip_tag_blocks(text, ["think", "analysis"])
        public = _strip_control_tokens(cleaned)

    thoughts = "\n\n".join(_strip_control_tokens(b) for b in analysis_blocks if b)
    return public.strip(), thoughts.strip()


_ROLE_HEADER_RE = re.compile(
    r"^\s*(analysis|reasoning|thoughts|final(?:\s+answer|\s+response)?|answer|response)\s*:\s*(.*)$",
    re.IGNORECASE,
)


def _split_role_headers(text: str) -> Tuple[str, str]:
    """
    Handles outputs that use explicit 'Analysis:' / 'Final:' style headers.
    """
    raw_lines = text.splitlines()
    lines = []
    for line in raw_lines:
        if _ROLE_HEADER_RE.match(line):
            split_match = re.search(r"\s+(final|answer|response)\s*:", line, re.IGNORECASE)
            if split_match:
                lines.append(line[:split_match.start()].rstrip())
                lines.append(line[split_match.start():].lstrip())
                continue
        lines.append(line)
    sections = {
        "analysis": [],
        "reasoning": [],
        "thoughts": [],
        "final": [],
        "answer": [],
        "response": [],
    }
    current = None
    found = False
    for line in lines:
        m = _ROLE_HEADER_RE.match(line)
        if m:
            found = True
            label = m.group(1).lower()
            if label.startswith("final"):
                label = "final"
            content = m.group(2).strip()
            current = label
            if content:
                sections[label].append(content)
            continue
        if current:
            sections[current].append(line)

    if not found:
        return "", ""

    public = "\n".join(sections["final"] + sections["answer"] + sections["response"]).strip()
    thoughts = "\n".join(sections["analysis"] + sections["reasoning"] + sections["thoughts"]).strip()
    return _strip_control_tokens(public), _strip_control_tokens(thoughts)


def split_thinking_block(text: str, marker: str = "</think>") -> Tuple[str, str]:
    """
    Returns (public_text, thoughts_text). If no marker exists, thoughts is empty.
    """
    return split_thinking_text(text, marker=marker)

# ----------------------------------------------------------------------
# Market data cache helpers
# ----------------------------------------------------------------------
def _market_cache_path() -> Path:
    cache_dir = Path(__file__).resolve().parents[2] / "data" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "market_data.json"

def _load_market_cache() -> Dict[str, Any]:
    path = _market_cache_path()
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception as e:
        print(f"[WARN] Failed to read market data cache: {e}")
        return {}

def _save_market_cache(cache: Dict[str, Any]) -> None:
    try:
        path = _market_cache_path()
        path.write_text(json.dumps(cache, indent=2, sort_keys=True))
    except Exception as e:
        print(f"[WARN] Failed to write market data cache: {e}")

def _today_key() -> str:
    return datetime.utcnow().date().isoformat()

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
    
    if not api_key_id or not api_secret_key:
        raise RuntimeError(
            "ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are required for historical price lookup."
        )

    headers = {
        "APCA-API-KEY-ID": api_key_id,
        "APCA-API-SECRET-KEY": api_secret_key
    }
    
    cache = _load_market_cache()
    cache_bucket = cache.setdefault("historical_prices", {})
    as_of = _today_key()

    for y in years:
        cache_key = f"{ticker}|{y}"
        cached = cache_bucket.get(cache_key)
        if cached and cached.get("as_of") == as_of:
            prices[y] = cached.get("price")
            continue
        try:
            year_end = date(int(str(y)), 12, 31)
        except (TypeError, ValueError):
            print(f"[WARN] Invalid year value for {ticker}: {y}. Skipping.")
            prices[y] = None
            continue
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
            if resp.status_code in (401, 403):
                raise RuntimeError(
                    f"Alpaca auth failed for {ticker}, year {y} (HTTP {resp.status_code}). "
                    "Check ALPACA_API_KEY_ID/ALPACA_API_SECRET_KEY and data subscription."
                )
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
            continue
        cache_bucket[cache_key] = {"as_of": as_of, "price": prices[y]}

    _save_market_cache(cache)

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

    year_pairs = []
    for key in metrics.keys():
        try:
            year_int = int(str(key))
        except (TypeError, ValueError):
            print(f"[WARN] Skipping non-year metrics key: {key}")
            continue
        year_pairs.append((year_int, key))
    sorted_years = [key for _, key in sorted(year_pairs, key=lambda x: x[0])]
    risk_free_rate = _safe_pct(
        (macro_data or {}).get("fred_metrics", {}).get("US 10-Year Treasury", {}).get("current")
    )
    if risk_free_rate is None:
        print("[WARN] Missing US 10-Year Treasury rate in macro data; defaulting risk_free_rate to 0.04")
        risk_free_rate = 0.04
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
def process_company(
    ticker,
    macro_data,
    tables_dir: Optional[Path] = None,
    alpaca_api_key_id: Optional[str] = None,
    alpaca_api_secret_key: Optional[str] = None,
):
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
            if tables_dir:
                output_path = Path(tables_dir) / f"{ticker}_extracted_tables.html"
            else:
                output_path = Path(f"{ticker}_extracted_tables.html")
            write_tables_to_html(all_tables, output_filename=str(output_path))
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

        if alpaca_api_key_id is None:
            alpaca_api_key_id = _get_env_or_warn(
                "ALPACA_API_KEY_ID",
                "market data lookups may fail.",
            )
        if alpaca_api_secret_key is None:
            alpaca_api_secret_key = _get_env_or_warn(
                "ALPACA_API_SECRET_KEY",
                "market data lookups may fail.",
            )

        # Pull key fundamentals from the latest year to enrich stock data
        revenue_val = None
        revenue_unit = None
        eps_val = None
        eps_unit = None
        net_income_val = None
        net_income_unit = None

        year_keys = sorted(metrics_results.keys())
        if year_keys:
            latest_year = year_keys[-1]
            data_latest = metrics_results[latest_year]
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

        # Fetch stock info once per company and reuse everywhere
        try:
            stock_info = get_stock_info(
                ticker=ticker,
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
            print(f"[ERROR] Could not retrieve stock info for {ticker}: {e}")
            stock_info = {}
        try:
            yql = f"https://query2.finance.yahoo.com/v10/finance/quoteSummary/{ticker}?modules=defaultKeyStatistics"
            beta_raw = requests.get(yql, timeout=15).json()["quoteSummary"]["result"][0]["defaultKeyStatistics"]["beta"]["raw"]
            stock_info["beta"] = beta_raw
        except Exception:
            stock_info["beta"] = None
        
        # Prepare for per-year valuations:
        # We need a historical share price for each year in metrics_results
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
                stock_info=stock_info,
                macro_data=macro_data
        )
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
        content = extract_public_text_from_response(json_response, default="")
        if content:
            return {"content": content}
        raise ValueError("empty content")
    except Exception as e:
        print(f"[ERROR] Could not extract business text from analysis: {e}")
        return {"content": "Parsing error - see logs."}


def format_metrics_results(metrics_results) -> str:
    """
    Format detailed metrics information from the table processing.
    """
    if not metrics_results:
        return "No metrics available."
    lines = []
    for year in sorted(metrics_results.keys()):
        data = metrics_results[year]
        lines.append(f"Year: {year}")
        lines.append("  Reported Attributes:")
        all_attrs = data.get("AllAttributes", {})
        for attr_name, attr_dict in sorted(all_attrs.items()):
            val = attr_dict.get("value")
            unit = attr_dict.get("unit") or ""
            if val is None:
                lines.append(f"  {attr_name}: NA")
            else:
                lines.append(f"  {attr_name}: {val:,.2f} {unit}".strip())

        ebitda = data.get("EBITDA", {})
        e_val = ebitda.get("value")
        e_unit = ebitda.get("unit") or ""
        if e_val is None:
            lines.append("  EBITDA: NA")
        else:
            lines.append(f"  EBITDA: {e_val:,.2f} {e_unit}".strip())

        te_rev = data.get("TotalExpenses/Revenue", {})
        te_inc = data.get("TotalExpenses/NetIncome", {})

        if te_rev.get("value") is None:
            lines.append("  (Total Expenses / Revenue): NA")
        else:
            lines.append(f"  (Total Expenses / Revenue): {te_rev['value']:.2f} {te_rev.get('unit','(ratio)')}")
        if te_inc.get("value") is None:
            lines.append("  (Total Expenses / Net Income): NA")
        else:
            lines.append(f"  (Total Expenses / Net Income): {te_inc['value']:.2f} {te_inc.get('unit','(ratio)')}")

        expense_ratios = data.get("ExpenseRatios", {})
        if expense_ratios:
            lines.append("  Expense Ratios vs Revenue & Net Income:")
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
                lines.append(
                    f"  {expense_name}: {exp_val_str} {exp_unit} | (Exp/Rev)={er_rev_str}, (Exp/Income)={er_inc_str}"
                )
        lines.append("")
    return "\n".join(lines).strip()


def print_metrics_results(metrics_results):
    """
    Print all detailed metrics information from the table processing.
    """
    print(format_metrics_results(metrics_results))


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


def format_competitor_aggregate(aggregated_competitor_stats) -> str:
    if not aggregated_competitor_stats:
        return "No competitor aggregates available."
    lines = []
    for year, metric_data in sorted(aggregated_competitor_stats.items()):
        lines.append(f"Year: {year}")
        for metric_name in ["EBITDA", "TotalExpenses/Revenue", "TotalExpenses/NetIncome"]:
            info_dict = metric_data.get(metric_name, {})
            avg_val = info_dict.get("average")
            med_val = info_dict.get("median")
            count = info_dict.get("count", 0)
            def f(n):
                return f"{n:.2f}" if n is not None else "N/A"
            lines.append(f"  {metric_name} -> Average: {f(avg_val)}, Median: {f(med_val)}, Count: {count}")
        exp_r = metric_data.get("ExpenseRatios", {})
        if exp_r:
            lines.append("  Sub-Expense Ratios (Avg & Median):")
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
                lines.append(f"  {exp_line}:")
                lines.append(f"    (Expense/Revenue) -> Avg: {f2(ravg)}, Median: {f2(rmed)}, Count: {rcount}")
                lines.append(f"    (Expense/NetIncome) -> Avg: {f2(iavg)}, Median: {f2(imed)}, Count: {icount}")
        lines.append("")
    return "\n".join(lines).strip()


def print_competitor_aggregate(aggregated_competitor_stats):
    print("\n========== AVERAGE / MEDIAN METRICS ACROSS COMPETITORS ==========")
    print(format_competitor_aggregate(aggregated_competitor_stats))


def format_stock_data(info) -> str:
    """
    Format all standard & extended stock data, including share_count, marketcap, P/S, P/E.
    """
    if not info:
        return "No stock data available."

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

    lines = []
    lines.append("Stock Data:")
    lines.append(f"  Most Recent Price: {fmt_or_na(info.get('most_recent_price'))}")
    lines.append(f"  Year Open: {fmt_or_na(info.get('year_open'))}")
    lines.append(f"  Year High: {fmt_or_na(info.get('year_high'))}")
    lines.append(f"  Year Low: {fmt_or_na(info.get('year_low'))}")
    lines.append(f"  LTM Stock Price Percentile: {fmt_or_na(info.get('ltm_percentile'), is_percent=True)}")
    lines.append(f"  LTM Return: {fmt_or_na(info.get('ltm_return'), is_percent=True)}")
    lines.append(f"  1-Month Return: {fmt_or_na(info.get('one_month_return'), is_percent=True)}")
    lines.append(f"  3-Month Return: {fmt_or_na(info.get('three_month_return'), is_percent=True)}")

    share_count = info.get("share_count")
    share_count_unit = info.get("share_count_unit") or ""
    marketcap = info.get("marketcap")
    marketcap_unit = info.get("marketcap_unit") or ""
    p_s = info.get("p_s_ratio")
    p_s_unit = info.get("p_s_ratio_unit") or ""
    p_e = info.get("p_e_ratio")
    p_e_unit = info.get("p_e_ratio_unit") or ""

    if any(x is not None for x in [share_count, marketcap, p_s, p_e]):
        lines.append("  Extended Financial Ratios:")
        lines.append(f"    Share Count: {fmt_or_na(share_count)} {share_count_unit}")
        lines.append(f"    Market Cap: {fmt_or_na(marketcap)} {marketcap_unit}")
        lines.append(f"    P/S Ratio: {fmt_or_na(p_s)} {p_s_unit}")
        lines.append(f"    P/E Ratio: {fmt_or_na(p_e)} {p_e_unit}")
    return "\n".join(lines)


def print_stock_data(info):
    """
    Print all standard & extended stock data, including share_count, marketcap, P/S, P/E.
    """
    print(format_stock_data(info))


def format_valuations_by_year(valuations_by_year) -> str:
    if not valuations_by_year:
        return "No valuations_by_year available."
    lines = []
    for yr in sorted(valuations_by_year.keys()):
        lines.append(f"Year: {yr}")
        for k, v in valuations_by_year[yr].items():
            lines.append(f"  {k}: {v}")
        lines.append("")
    return "\n".join(lines).strip()


def build_report_context(
    primary_company_data: Dict[str, Any],
    competitor_datasets: list,
    aggregated_competitor_stats: Dict[str, Any],
    aggregated_stock_data: Dict[str, Any],
    spy_info: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Build a structured, deterministic context string for LLM prompts.
    """
    parts = []
    primary_ticker = primary_company_data.get("ticker", "N/A")
    filing_date = primary_company_data.get("filing_date", "N/A")
    biz_info = extract_business_text_from_analysis(primary_company_data.get("business_analysis_json"))

    parts.append("## Primary Company")
    parts.append(f"Ticker: {primary_ticker}")
    parts.append(f"Filing Date: {filing_date}")
    parts.append("### Business Description")
    parts.append(biz_info.get("content", "No business analysis available."))
    parts.append("### Stock Data")
    parts.append(format_stock_data(primary_company_data.get("stock_info")))
    parts.append("### Metrics")
    parts.append(format_metrics_results(primary_company_data.get("metrics_results", {})))
    parts.append("### Valuations by Year")
    parts.append(format_valuations_by_year(primary_company_data.get("valuations_by_year", {})))

    parts.append("## Competitors")
    competitor_list = primary_company_data.get("competitors", [])
    parts.append(f"Tickers: {', '.join(competitor_list) if competitor_list else 'None'}")
    for comp_data in competitor_datasets:
        comp_ticker = comp_data.get("ticker", "N/A")
        comp_filing_date = comp_data.get("filing_date", "N/A")
        comp_biz_info = extract_business_text_from_analysis(comp_data.get("business_analysis_json"))
        parts.append(f"### Competitor: {comp_ticker}")
        parts.append(f"Filing Date: {comp_filing_date}")
        parts.append("Business Description:")
        parts.append(comp_biz_info.get("content", "No business analysis available."))
        parts.append("Stock Data:")
        parts.append(format_stock_data(comp_data.get("stock_info")))
        parts.append("Metrics:")
        parts.append(format_metrics_results(comp_data.get("metrics_results", {})))
        parts.append("Valuations by Year:")
        parts.append(format_valuations_by_year(comp_data.get("valuations_by_year", {})))

    parts.append("## Competitor Aggregates")
    parts.append(format_competitor_aggregate(aggregated_competitor_stats))
    parts.append("## Stock Aggregates (All Companies)")
    parts.append(format_stock_aggregates(aggregated_stock_data))

    if spy_info:
        parts.append("## SPY Stock Data")
        parts.append(format_stock_data(spy_info))

    return "\n".join([p for p in parts if p]).strip()


def build_findings_pack(
    primary_company_data: Dict[str, Any],
    macro_findings: str,
    management_findings: str,
    porter_findings: str,
    industry_findings: str,
    financial_findings: str,
    valuation_findings: str,
    risks_findings: str,
) -> str:
    """
    Build a consolidated findings pack for synthesis and executive summary.
    """
    parts = []
    ticker = primary_company_data.get("ticker", "N/A")
    filing_date = primary_company_data.get("filing_date", "N/A")
    biz_info = extract_business_text_from_analysis(primary_company_data.get("business_analysis_json"))

    parts.append("## Findings Pack")
    parts.append(f"Ticker: {ticker}")
    parts.append(f"Filing Date: {filing_date}")
    parts.append("### Business Description")
    parts.append(biz_info.get("content", "No business analysis available."))
    parts.append("### Macro Environment (Findings)")
    parts.append(macro_findings or "No macro findings available.")
    parts.append("### Management & Governance (Findings)")
    parts.append(management_findings or "No management findings available.")
    parts.append("### Porter's Five Forces (Findings)")
    parts.append(porter_findings or "No Porter findings available.")
    parts.append("### Industry & Competitive (Findings)")
    parts.append(industry_findings or "No industry findings available.")
    parts.append("### Financial Analysis (Findings)")
    parts.append(financial_findings or "No financial findings available.")
    parts.append("### Valuation (Findings)")
    parts.append(valuation_findings or "No valuation findings available.")
    parts.append("### Risks & Catalysts (Findings)")
    parts.append(risks_findings or "No risks findings available.")

    return "\n".join([p for p in parts if p]).strip()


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


def format_stock_aggregates(aggregated_stock_data) -> str:
    if not aggregated_stock_data:
        return "No aggregated stock data available."
    lines = []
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
        lines.append(f"{label} -> Average: {f2(avg_v)}, Median: {f2(med_v)}, Count: {count}")
    return "\n".join(lines)


def print_stock_aggregates(aggregated_stock_data):
    print("\n==== AVERAGE / MEDIAN STOCK DATA ACROSS ALL COMPANIES ====")
    print(format_stock_aggregates(aggregated_stock_data))

def save_markdown_report(markdown_text, output_filename="report.md"):
    """
    Saves Markdown text as a .md report file.
    Uses simple print statements for error logging.
    """
    try:
        output_path = Path(output_filename)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            f.write(markdown_text)
        print(f"[INFO] Markdown report generated: {output_path}")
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
    else:
        text = extract_public_text_from_response(thesis_response, default="")

    thesis  = _extract_thesis_sentence(text)
    rating  = parse_rating(text)
    insight = extract_novel_insight(text)
    return thesis, rating, insight


def run_report(
    primary_ticker: str = "GOOG",
    output_dir: Union[str, Path] = "outputs/reports",
    tables_dir: Union[str, Path] = "outputs/tables",
):
    load_env_file()
    output_dir = Path(output_dir)
    tables_dir = Path(tables_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    from .llm import financials as financials_llm
    from .llm import macro as macro_llm

    generate_investment_report = financials_llm.generate_investment_report
    generate_valuation_section = financials_llm.generate_valuation_section
    generate_risks_and_catalysts_section = financials_llm.generate_risks_and_catalysts_section
    generate_industry_and_competitive_section = financials_llm.generate_industry_and_competitive_section
    generate_management_and_governance_section = financials_llm.generate_management_and_governance_section
    generate_executive_summary = financials_llm.generate_executive_summary
    generate_thesis_and_insight = financials_llm.generate_thesis_and_insight
    generate_porters_five_forces_analysis = financials_llm.generate_porters_five_forces_analysis
    generate_macro_environment_section = macro_llm.generate_macro_environment_section

    llm_base_url, llm_model = _resolve_llm_config()
    llm_auth_token = _resolve_auth_token(llm_base_url, "LLM")
    macro_base_url, macro_model = llm_base_url, llm_model
    macro_auth_token = _resolve_auth_token(macro_base_url, "Macro LLM")

    alpaca_api_key_id = _get_env_or_warn(
        "ALPACA_API_KEY_ID",
        "market data lookups may fail.",
    )
    alpaca_api_secret_key = _get_env_or_warn(
        "ALPACA_API_SECRET_KEY",
        "market data lookups may fail.",
    )

    macro_results = get_macro_metrics()  # from macro/data.py
    fred_metrics  = macro_results.get("fred_metrics", {})
    markov_info   = macro_results.get("markov_info", {})

    # Basic sanity check
    if not fred_metrics:
        print("[WARNING] fred_metrics is empty – LLM prompt will be thin.")

    primary_company_data = process_company(
        primary_ticker,
        macro_results,
        tables_dir=tables_dir,
        alpaca_api_key_id=alpaca_api_key_id,
        alpaca_api_secret_key=alpaca_api_secret_key,
    )

    #------------------ Print the standard console info about business & metrics ------------------
    biz_info = extract_business_text_from_analysis(primary_company_data["business_analysis_json"])
    print("\n========== BUSINESS DESCRIPTION / MODEL / SCOPE ==========")
    print(biz_info["content"])
    print(f"\nFiling Date for {primary_ticker}: {primary_company_data.get('filing_date', 'N/A')}")

    print(f"\n========== CURRENT STOCK DATA FOR: {primary_ticker} ==========")
    print_stock_data(primary_company_data.get("stock_info"))

    print(f"\n========== BUSINESS METRICS FOR: {primary_ticker} ==========")
    print_metrics_results(primary_company_data["metrics_results"])

    #--- Print all valuations_by_year ---
    print("\n========== VALUATIONS BY YEAR FOR PRIMARY COMPANY ==========")
    print(format_valuations_by_year(primary_company_data.get("valuations_by_year", {})))

    # Competitors
    competitors = primary_company_data["competitors"]
    print(f"\n========== COMPETITORS FOR {primary_ticker}: ==========")
    print(competitors)

    # Process competitors
    competitor_datasets = []
    for comp_ticker in competitors:
        try:
            comp_data = process_company(
                comp_ticker,
                macro_results,
                tables_dir=tables_dir,
                alpaca_api_key_id=alpaca_api_key_id,
                alpaca_api_secret_key=alpaca_api_secret_key,
            )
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
        print(format_valuations_by_year(comp_data.get("valuations_by_year", {})))

    # Aggregated competitor metrics
    all_competitors_metrics = [c["metrics_results"] for c in competitor_datasets]
    aggregated_competitor_stats = compute_average_and_median(all_competitors_metrics)
    print_competitor_aggregate(aggregated_competitor_stats)

    # Stock aggregator
    all_company_data = [primary_company_data] + competitor_datasets
    aggregated_stock_data = compute_average_and_median_stock(all_company_data)
    print_stock_aggregates(aggregated_stock_data)

    #------------------ Add SPY as a standard market feature ------------------
    spy_info = None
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

    # Structured prompt context (replaces stdout capture)
    report_context = build_report_context(
        primary_company_data=primary_company_data,
        competitor_datasets=competitor_datasets,
        aggregated_competitor_stats=aggregated_competitor_stats,
        aggregated_stock_data=aggregated_stock_data,
        spy_info=spy_info,
    )

    FORCE_RATING = "Strong Sell" #os.getenv("FORCE_RATING")          # e.g. "Hold" to override

    thoughts_dump = []

    def _extract_text(resp, label: str) -> str:
        public, thoughts = extract_text_and_thoughts_from_response(resp)
        if thoughts:
            thoughts_dump.append((label, thoughts))
        return public or ""

    print("[INFO] Calling LLM to generate Macro Environment findings pack…")
    macro_findings_resp = call_r1_api(
        generate_macro_environment_section,
        macro_data=macro_results,
        markov_info=markov_info,
        auth_token=macro_auth_token,
        model=macro_model,
        base_url=macro_base_url,
        mode="findings",
    )
    macro_findings = _extract_text(macro_findings_resp, "Macro Findings Pack")

    # Retrieve section 1 text from the 10-K (if it's stored in the data structure)
    sec_10k_section_1 = primary_company_data.get("business_section_text", "No Section 1 text found.")

    item5_data = get_all_item5_data(primary_ticker)
    def14a_data = get_governance_data(primary_ticker)
    form4_data = get_latest_form4_trades(primary_ticker)
    form4_text  = json.dumps(form4_data, indent=2)

    #=====================================================
    # Findings Packs (all sections)
    #=====================================================
    management_findings_resp = call_r1_api(
        generate_management_and_governance_section,
        ticker=primary_ticker,
        filing_8k=item5_data,
        def_14a_filing=def14a_data,
        form_4_filing=form4_text,
        auth_token=llm_auth_token,
        thesis="",
        novel_insight="",
        model=llm_model,
        base_url=llm_base_url,
        mode="findings",
    )
    management_findings = _extract_text(management_findings_resp, "Management Findings Pack")

    porter_findings_resp = call_r1_api(
        generate_porters_five_forces_analysis,
        ticker=primary_ticker,
        script_output=report_context,
        macro_data=macro_findings,
        auth_token=llm_auth_token,
        thesis="",
        novel_insight="",
        model=llm_model,
        base_url=llm_base_url,
        mode="findings",
    )
    porter_findings = _extract_text(porter_findings_resp, "Porter Findings Pack")

    industry_findings_resp = call_r1_api(
        generate_industry_and_competitive_section,
        ticker=primary_ticker,
        script_output=report_context,
        macro_data=macro_findings,
        auth_token=llm_auth_token,
        thesis="",
        novel_insight="",
        model=llm_model,
        base_url=llm_base_url,
        mode="findings",
    )
    industry_findings = _extract_text(industry_findings_resp, "Industry Findings Pack")

    ltm_percentile = 50.0
    if (
        primary_company_data.get("stock_info") and
        primary_company_data["stock_info"].get("ltm_percentile") is not None
    ):
        ltm_percentile = primary_company_data["stock_info"]["ltm_percentile"]

    financial_findings_resp = call_r1_api(
        generate_investment_report,
        ticker=primary_ticker,
        ltm_percentile=ltm_percentile,
        script_output=report_context,
        auth_token=llm_auth_token,
        thesis="",
        novel_insight="",
        model=llm_model,
        base_url=llm_base_url,
        mode="findings",
    )
    financial_findings = _extract_text(financial_findings_resp, "Financial Findings Pack")

    valuation_findings_resp = call_r1_api(
        generate_valuation_section,
        ticker=primary_ticker,
        script_output=report_context,
        auth_token=llm_auth_token,
        thesis="",
        novel_insight="",
        model=llm_model,
        base_url=llm_base_url,
        mode="findings",
    )
    valuation_findings = _extract_text(valuation_findings_resp, "Valuation Findings Pack")

    risks_findings_resp = call_r1_api(
        generate_risks_and_catalysts_section,
        ticker=primary_ticker,
        script_output=report_context,
        macro_data=macro_findings,
        sec_10k_section_1=sec_10k_section_1,
        auth_token=llm_auth_token,
        thesis="",
        novel_insight="",
        model=llm_model,
        base_url=llm_base_url,
        mode="findings",
    )
    risks_findings = _extract_text(risks_findings_resp, "Risks & Catalysts Findings Pack")

    #=====================================================
    # Consolidated Findings Pack for synthesis
    #=====================================================
    findings_pack = build_findings_pack(
        primary_company_data=primary_company_data,
        macro_findings=macro_findings,
        management_findings=management_findings,
        porter_findings=porter_findings,
        industry_findings=industry_findings,
        financial_findings=financial_findings,
        valuation_findings=valuation_findings,
        risks_findings=risks_findings,
    )

    #=====================================================
    # Thesis + Insight (from findings pack)
    #=====================================================
    thesis_payload = {
        "ticker": primary_ticker,
        "script_output": findings_pack,
        "macro_data": macro_findings,
        "force_rating": None
    }
    thesis_response = call_r1_api(
        generate_thesis_and_insight,
        **thesis_payload,
        auth_token=llm_auth_token,
        model=llm_model,
        base_url=llm_base_url,
    )

    r1_thesis = _extract_text(thesis_response, "Thesis & Insight")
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

    #=====================================================
    # Executive Summary (from findings pack)
    #=====================================================
    exec_resp = call_r1_api(
        generate_executive_summary,
        ticker=primary_ticker,
        complete_report_text=findings_pack,
        auth_token=llm_auth_token,
        thesis=r1_thesis,
        novel_insight=novel_insight,
        model=llm_model,
        base_url=llm_base_url,
    )
    r1_exec_public = _extract_text(exec_resp, "Executive Summary")

    #=====================================================
    # Final Framing per Section (uses exec summary + findings)
    #=====================================================
    management_framing_resp = call_r1_api(
        generate_management_and_governance_section,
        ticker=primary_ticker,
        filing_8k=item5_data,
        def_14a_filing=def14a_data,
        form_4_filing=form4_text,
        auth_token=llm_auth_token,
        thesis=r1_thesis,
        novel_insight=novel_insight,
        model=llm_model,
        base_url=llm_base_url,
        mode="framing",
        exec_summary=r1_exec_public,
        findings_pack=management_findings,
    )
    management_framing = _extract_text(management_framing_resp, "Management Final Framing")

    porter_framing_resp = call_r1_api(
        generate_porters_five_forces_analysis,
        ticker=primary_ticker,
        script_output=report_context,
        macro_data=macro_findings,
        auth_token=llm_auth_token,
        thesis=r1_thesis,
        novel_insight=novel_insight,
        model=llm_model,
        base_url=llm_base_url,
        mode="framing",
        exec_summary=r1_exec_public,
        findings_pack=porter_findings,
    )
    porter_framing = _extract_text(porter_framing_resp, "Porter Final Framing")

    industry_framing_resp = call_r1_api(
        generate_industry_and_competitive_section,
        ticker=primary_ticker,
        script_output=report_context,
        macro_data=macro_findings,
        auth_token=llm_auth_token,
        thesis=r1_thesis,
        novel_insight=novel_insight,
        model=llm_model,
        base_url=llm_base_url,
        mode="framing",
        exec_summary=r1_exec_public,
        findings_pack=industry_findings,
    )
    industry_framing = _extract_text(industry_framing_resp, "Industry Final Framing")

    financial_framing_resp = call_r1_api(
        generate_investment_report,
        ticker=primary_ticker,
        ltm_percentile=ltm_percentile,
        script_output=report_context,
        auth_token=llm_auth_token,
        thesis=r1_thesis,
        novel_insight=novel_insight,
        model=llm_model,
        base_url=llm_base_url,
        mode="framing",
        exec_summary=r1_exec_public,
        findings_pack=financial_findings,
    )
    financial_framing = _extract_text(financial_framing_resp, "Financial Final Framing")

    valuation_framing_resp = call_r1_api(
        generate_valuation_section,
        ticker=primary_ticker,
        script_output=report_context,
        auth_token=llm_auth_token,
        thesis=r1_thesis,
        novel_insight=novel_insight,
        model=llm_model,
        base_url=llm_base_url,
        mode="framing",
        exec_summary=r1_exec_public,
        findings_pack=valuation_findings,
    )
    valuation_framing = _extract_text(valuation_framing_resp, "Valuation Final Framing")

    risks_framing_resp = call_r1_api(
        generate_risks_and_catalysts_section,
        ticker=primary_ticker,
        script_output=report_context,
        macro_data=macro_findings,
        sec_10k_section_1=sec_10k_section_1,
        auth_token=llm_auth_token,
        thesis=r1_thesis,
        novel_insight=novel_insight,
        model=llm_model,
        base_url=llm_base_url,
        mode="framing",
        exec_summary=r1_exec_public,
        findings_pack=risks_findings,
    )
    risks_framing = _extract_text(risks_framing_resp, "Risks & Catalysts Final Framing")

    macro_framing_resp = call_r1_api(
        generate_macro_environment_section,
        macro_data=macro_results,
        markov_info=markov_info,
        auth_token=macro_auth_token,
        model=macro_model,
        base_url=macro_base_url,
        mode="framing",
        exec_summary=r1_exec_public,
        findings_pack=macro_findings,
    )
    macro_framing = _extract_text(macro_framing_resp, "Macro Final Framing")
    #=====================================================
    # Our "business writeup" is the LLM's raw business_text
    #=====================================================
    extracted_biz_writeup = extract_business_text_from_analysis(
        primary_company_data["business_analysis_json"]
    )["content"]

    #=====================================================
    # Build the final output
    #=====================================================
    final_markdown_parts = []
    final_markdown_parts.append(r1_exec_public)
    final_markdown_parts.append("## Business Writeup\n")
    final_markdown_parts.append(extracted_biz_writeup)
    final_markdown_parts.append("## Management and Governance\n")
    final_markdown_parts.append(management_findings)
    final_markdown_parts.append(management_framing)
    final_markdown_parts.append("\n## Porter's Five Forces Analysis\n")
    final_markdown_parts.append(porter_findings)
    final_markdown_parts.append(porter_framing)
    final_markdown_parts.append("\n## Industry & Competition\n")
    final_markdown_parts.append(industry_findings)
    final_markdown_parts.append(industry_framing)
    final_markdown_parts.append("\n## Financials\n")
    final_markdown_parts.append(financial_findings)
    final_markdown_parts.append(financial_framing)
    final_markdown_parts.append("\n## Valuation\n")
    final_markdown_parts.append(valuation_findings)
    final_markdown_parts.append(valuation_framing)
    final_markdown_parts.append("\n## Investment Risks and Catalysts\n")
    final_markdown_parts.append(risks_findings)
    final_markdown_parts.append(risks_framing)

    #=====================================================
    # Append Macro Section and Thoughts
    #=====================================================
    final_markdown_parts.append("\n## APPENDIX - Macroeconomic Environment\n")
    if macro_findings:
        final_markdown_parts.append(macro_findings)
    if macro_framing:
        final_markdown_parts.append(macro_framing)

    if thoughts_dump:
        final_markdown_parts.append("\n## APPENDIX (R1 Thoughts)\n")
        for label, thoughts in thoughts_dump:
            final_markdown_parts.append(f"\n--- {label} ---\n")
            final_markdown_parts.append(thoughts)

    combined_report_md = "\n".join(final_markdown_parts)

    report_date = datetime.now().strftime("%Y%m%d")
    model_slug = _slug_model(llm_model)
    report_slug = f"{primary_ticker}_report_{report_date}_{model_slug}"
    rendered_report_md = render_charts_in_text(
        combined_report_md,
        output_dir=output_dir,
        report_slug=report_slug,
    )
    print(rendered_report_md)

    report_path = output_dir / f"{report_slug}.md"
    save_markdown_report(rendered_report_md, report_path)

    if report_context:
        context_md = "## Full Data Context (Structured)\n\n" + report_context
        context_path = output_dir / f"{report_slug}_data_context.md"
        save_markdown_report(context_md, context_path)


if __name__ == "__main__":
    if not os.environ.get("OPENAI_API_KEY"):
        print("Note: OPENAI_API_KEY environment variable is not set; GPT calls may fail if needed.")
    run_report()
