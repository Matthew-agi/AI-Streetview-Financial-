import os
import sys
import json
from pathlib import Path
import requests
from datetime import datetime
from dateutil.relativedelta import relativedelta

CACHE_FILENAME = "market_data.json"

def _combine_units_add_sub(units_list):
    """
    If we are adding or subtracting multiple values, 
    all must share the **exact** same unit string to keep it. 
    Otherwise None.
    """
    # Filter out None
    valid = [u for u in units_list if u is not None]
    if not valid:
        return None  # all were None
    # Check if all are identical
    if len(set(valid)) == 1:
        return valid[0]
    return None

def _combine_units_multiply(unit1, unit2):
    """
    For multiply, new_unit = f"({unit1}*{unit2})" 
    if both are non-None. Otherwise None.
    """
    if not unit1 or not unit2:
        return None
    return f"({unit1}*{unit2})"

def _combine_units_divide(unit1, unit2):
    """
    For divide, new_unit = f"({unit1}/{unit2})"
    if both are non-None. Otherwise None.
    """
    if not unit1 or not unit2:
        return None
    return f"({unit1}/{unit2})"

def _empty_return():
    """
    Helper function for an empty dictionary with all fields set to None.
    """
    return {
        "most_recent_price": None,
        "year_open": None,
        "previous_month_open": None,
        "three_months_ago_open": None,
        "year_high": None,
        "year_low": None,
        "ltm_percentile": None,
        "ltm_return": None,
        "one_month_return": None,
        "three_month_return": None,
        "share_count": None,
        "share_count_unit": None,
        "marketcap": None,
        "marketcap_unit": None,
        "p_s_ratio": None,
        "p_s_ratio_unit": None,
        "p_e_ratio": None,
        "p_e_ratio_unit": None
    }

def _cache_path() -> Path:
    cache_dir = Path(__file__).resolve().parents[2] / "data" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / CACHE_FILENAME

def _load_cache() -> dict:
    path = _cache_path()
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception as e:
        print(f"[WARN] Failed to read market data cache: {e}")
        return {}

def _save_cache(cache: dict) -> None:
    try:
        path = _cache_path()
        path.write_text(json.dumps(cache, indent=2, sort_keys=True))
    except Exception as e:
        print(f"[WARN] Failed to write market data cache: {e}")

def _date_key(value) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "")).date().isoformat()
        except Exception:
            pass
    return datetime.utcnow().date().isoformat()

def _stock_cache_key(
    ticker: str,
    timeframe: str,
    feed: str,
    adjustment: str,
    limit: int,
    start_date: str,
    end_date: str,
) -> str:
    return "|".join(
        [
            ticker,
            timeframe,
            feed,
            adjustment,
            str(limit),
            _date_key(start_date),
            _date_key(end_date),
        ]
    )

def get_stock_info(
    ticker: str,
    api_key_id: str,
    api_secret_key: str,
    start_date: str = None,
    end_date: str = None,
    timeframe: str = "1Day",
    feed: str = "iex",
    limit: int = 1000,
    adjustment: str = "raw",
    # Optional financial metrics:
    revenue: float = None,
    revenue_unit: str = None,     # NEW: pass in the unit from your chart data
    eps: float = None,
    eps_unit: str = None,         # e.g. "USD/share"
    net_income: float = None,
    net_income_unit: str = None   # e.g. "USD million"
):
    """
    Fetches stock data using Alpaca's Market Data API and calculates:
      - Most recent price (last bar's close)
      - LTM stock price percentile (using year high and year low)
      - 1-month return in percent
      - 3-month return in percent
      - Year high and year low
      - Year open (first bar's open)
    And, if revenue, eps, net_income, and their units are all provided:
      - share_count = (net_income / eps)
      - marketcap = (share_count * most_recent_price)
      - p_s_ratio = (marketcap / revenue)
      - p_e_ratio = (marketcap / net_income)
    All with correct derived units.
    """

    now = datetime.utcnow()
    had_error = False
    if end_date is None:
        end_date = now.isoformat() + "Z"
    if start_date is None:
        try:
            dt_end = datetime.fromisoformat(end_date.rstrip("Z"))
            dt_start = dt_end - relativedelta(years=1)
            start_date = dt_start.isoformat() + "Z"
        except Exception as e:
            print(f"Error parsing end_date: {e}")
            dt_start = now - relativedelta(years=1)
            start_date = dt_start.isoformat() + "Z"

    cache = _load_cache()
    cache_key = _stock_cache_key(
        ticker=ticker,
        timeframe=timeframe,
        feed=feed,
        adjustment=adjustment,
        limit=limit,
        start_date=start_date,
        end_date=end_date,
    )
    cache_bucket = cache.get("stock_info", {})
    as_of = _date_key(end_date)
    cached = cache_bucket.get(cache_key)
    if cached and cached.get("as_of") == as_of:
        cached_result = cached.get("result")
        if isinstance(cached_result, dict):
            return cached_result

    base_url = "https://data.alpaca.markets/v2/stocks/bars"
    params = {
        "symbols": ticker,
        "timeframe": timeframe,
        "start": start_date,
        "end": end_date,
        "limit": limit,
        "adjustment": adjustment,
        "feed": feed,
        "sort": "asc"
    }

    headers = {
        "APCA-API-KEY-ID": api_key_id,
        "APCA-API-SECRET-KEY": api_secret_key,
        "accept": "application/json"
    }

    try:
        response = requests.get(base_url, params=params, headers=headers)
        response.raise_for_status()
    except Exception as e:
        print(f"Network error occurred: {e}")
        return _empty_return()

    try:
        data = response.json()
    except Exception as e:
        print(f"Error parsing JSON: {e}")
        return _empty_return()

    if response.status_code != 200:
        print(f"API error: {response.status_code} => {data}")
        return _empty_return()

    try:
        bars = data["bars"][ticker]
    except KeyError:
        print("No bars found for the specified ticker.")
        return _empty_return()

    if not bars:
        print("Bars list is empty.")
        return _empty_return()

    # 1) Basic bar data analysis
    most_recent_bar = bars[-1]
    most_recent_price = most_recent_bar.get("c")
    # We'll assume price in "USD"
    price_unit = "USD" if most_recent_price is not None else None

    try:
        year_open = bars[0]["o"]
    except Exception as e:
        print(f"Error retrieving year open: {e}")
        year_open = None
        had_error = True

    try:
        all_highs = [bar["h"] for bar in bars]
        all_lows = [bar["l"] for bar in bars]
        year_high = max(all_highs)
        year_low = min(all_lows)
    except Exception as e:
        print(f"Error computing year high/low: {e}")
        year_high = None
        year_low = None
        had_error = True

    # LTM percentile
    ltm_percentile = None
    try:
        if (year_high is not None and year_low is not None 
            and (year_high - year_low) != 0 
            and most_recent_price is not None):
            ltm_percentile = (most_recent_price - year_low) / (year_high - year_low) * 100
    except Exception as e:
        print(f"Error computing LTM percentile: {e}")
        ltm_percentile = None
        had_error = True

    def _parse_bar_time(b):
        return datetime.fromisoformat(b["t"].replace("Z", ""))

    try:
        last_bar_time = _parse_bar_time(most_recent_bar)
    except Exception as e:
        print(f"Error parsing bar time: {e}")
        last_bar_time = None
        had_error = True

    def find_bar_open_for_date(target_date, bars_list):
        nonlocal had_error
        for bar in bars_list:
            try:
                bar_time = _parse_bar_time(bar)
                if bar_time >= target_date:
                    return bar["o"]
            except Exception as e:
                print(f"Skipping bar due to parse error: {e}")
                had_error = True
        return None

    previous_month_open = None
    three_months_ago_open = None
    if last_bar_time:
        one_month_ago = last_bar_time - relativedelta(months=1)
        three_month_ago = last_bar_time - relativedelta(months=3)
        previous_month_open = find_bar_open_for_date(one_month_ago, bars)
        three_months_ago_open = find_bar_open_for_date(three_month_ago, bars)

    def calculate_return(new_price, base_price):
        nonlocal had_error
        try:
            if base_price is not None and base_price != 0:
                return (new_price - base_price) / base_price * 100
            else:
                return None
        except Exception as e:
            print(f"Error calculating return: {e}")
            had_error = True
            return None

    ltm_return = calculate_return(most_recent_price, year_open)
    one_month_return = calculate_return(most_recent_price, previous_month_open)
    three_month_return = calculate_return(most_recent_price, three_months_ago_open)

    results = {
        "most_recent_price": most_recent_price,
        "year_open": year_open,
        "previous_month_open": previous_month_open,
        "three_months_ago_open": three_months_ago_open,
        "year_high": year_high,
        "year_low": year_low,
        "ltm_percentile": ltm_percentile,
        "ltm_return": ltm_return,
        "one_month_return": one_month_return,
        "three_month_return": three_month_return,
        "share_count": None,
        "share_count_unit": None,
        "marketcap": None,
        "marketcap_unit": None,
        "p_s_ratio": None,
        "p_s_ratio_unit": None,
        "p_e_ratio": None,
        "p_e_ratio_unit": None
    }

    # 2) Now handle the extended fields if all are present
    # revenue, revenue_unit, eps, eps_unit, net_income, net_income_unit, and most_recent_price, price_unit
    if (revenue is not None and revenue_unit 
        and eps is not None and eps_unit
        and net_income is not None and net_income_unit
        and most_recent_price is not None and price_unit is not None
        ):
        try:
            # share_count = net_income / eps
            share_count_value = None
            share_count_unit = None
            if eps != 0:
                share_count_value = net_income / eps
                share_count_unit = _combine_units_divide(net_income_unit, eps_unit)

            # marketcap = share_count * most_recent_price
            marketcap_value = None
            marketcap_unit = None
            if share_count_value is not None:
                marketcap_value = share_count_value * most_recent_price
                marketcap_unit = _combine_units_multiply(share_count_unit, price_unit)

            # p_s_ratio = marketcap / revenue
            p_s_value = None
            p_s_unit = None
            if (marketcap_value is not None and revenue != 0):
                p_s_value = marketcap_value / revenue
                p_s_unit = _combine_units_divide(marketcap_unit, revenue_unit)

            # p_e_ratio = marketcap / net_income
            p_e_value = None
            p_e_unit = None
            if (marketcap_value is not None and net_income != 0):
                p_e_value = marketcap_value / net_income
                p_e_unit = _combine_units_divide(marketcap_unit, net_income_unit)

            results["share_count"] = share_count_value
            results["share_count_unit"] = share_count_unit
            results["marketcap"] = marketcap_value
            results["marketcap_unit"] = marketcap_unit
            results["p_s_ratio"] = p_s_value
            results["p_s_ratio_unit"] = p_s_unit
            results["p_e_ratio"] = p_e_value
            results["p_e_ratio_unit"] = p_e_unit

        except Exception as e:
            print(f"Error computing MarketCap/P-S/P-E: {e}")
            had_error = True

    if not had_error:
        cache.setdefault("stock_info", {})[cache_key] = {
            "as_of": as_of,
            "result": results,
        }
        _save_cache(cache)
    else:
        print("[WARN] Market data errors detected; skipping cache write.")

    return results



# Example usage (remember to replace with your real credentials):
if __name__ == "__main__":
    ticker = "GOOG"
    api_key_id = os.getenv("ALPACA_API_KEY_ID")
    api_secret_key = os.getenv("ALPACA_API_SECRET_KEY")
    if not api_key_id or not api_secret_key:
        print("[ERROR] ALPACA_API_KEY_ID/ALPACA_API_SECRET_KEY not set.")
        sys.exit(1)
    
    info = get_stock_info(ticker, api_key_id, api_secret_key)
    print("Stock Information:")
    print(info)
    
    # Print percent returns with formatting if they exist
    if info["ltm_return"] is not None:
        print(f"LTM (Year Open to Now) Return: {info['ltm_return']:.2f}%")
    else:
        print("LTM (Year Open to Now) Return: N/A")
    
    if info["one_month_return"] is not None:
        print(f"1-Month Return: {info['one_month_return']:.2f}%")
    else:
        print("1-Month Return: N/A")
    
    if info["three_month_return"] is not None:
        print(f"3-Month Return: {info['three_month_return']:.2f}%")
    else:
        print("3-Month Return: N/A")
    
    if info["ltm_percentile"] is not None:
        print(f"LTM Stock Price Percentile: {info['ltm_percentile']:.2f}%")
    else:
        print("LTM Stock Price Percentile: N/A")
    
    if info["year_open"] is not None:
        print(f"Year Open: {info['year_open']:.2f}")
    else:
        print("Year Open: N/A")
