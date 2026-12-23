"""
valuation.py

This module implements several valuation strategies:
    1. Discounted Cash Flow (DCF)
    2. Dividend Discount Model (DDM)
    3. Economic Value Added (EVA)
    4. Relative Valuation using Multiples
    5. Scenario Analysis

Below, extensive print statements have been added for step-by-step logging,
along with helpers for CAGR, delta NWC, and EV/equity bridges.
"""
def _safe_pct(val):
    """
    Convert '4.405' → 0.04405, '13.5 %' → 0.135, 0.07 → 0.07.
    Returns None if conversion fails.
    """
    if val is None:
        return None
    try:
        if isinstance(val, str):
            val = val.strip().replace('%', '')
            val = float(val)
        # now val is a float
        if val > 1:         # assume it's expressed in percent points
            val /= 100.0
        return val
    except Exception:
        return None


def compute_cagr(start_value, end_value, years):
    """
    Compute CAGR using numeric levels (not deltas).
    Returns None if inputs are invalid.
    """
    try:
        if start_value is None or end_value is None or years <= 0:
            return None
        if start_value <= 0 or end_value <= 0:
            return None
        return (end_value / start_value) ** (1 / years) - 1
    except Exception:
        return None


def derive_gdp_cagr(macro_dict):
    """
    Extract GDP CAGR from numeric GDP levels embedded in macro_dict.
    Expects macro_dict["gdp_levels"] = {"current": <float>, "5_years_ago": <float>}
    and optional "lookback_years".
    """
    try:
        gdp_levels = macro_dict.get("gdp_levels") or {}
        current = gdp_levels.get("current")
        past = gdp_levels.get("5_years_ago") or gdp_levels.get("60_months_ago")
        lookback_years = gdp_levels.get("lookback_years") or 5
        if lookback_years <= 0:
            lookback_years = 5
        return compute_cagr(past, current, lookback_years)
    except Exception:
        return None


def calculate_change_in_nwc(
    current_assets,
    current_liabilities,
    previous_assets=None,
    previous_liabilities=None,
    explicit_change=None,
):
    """
    Calculate delta NWC if possible.
    Uses explicit_change if provided, otherwise computes from current/previous NWC.
    Returns None if inputs are insufficient.
    """
    if explicit_change is not None:
        return explicit_change
    if None in (current_assets, current_liabilities, previous_assets, previous_liabilities):
        return None
    current_nwc = current_assets - current_liabilities
    previous_nwc = previous_assets - previous_liabilities
    return current_nwc - previous_nwc


def compute_enterprise_value(market_cap, total_debt, cash):
    """
    Enterprise value = market cap + total debt - cash.
    """
    if market_cap is None:
        return None
    return (market_cap or 0) + (total_debt or 0) - (cash or 0)


def enterprise_to_equity_value(
    enterprise_value,
    cash,
    total_debt,
    minority_interest=None,
    preferred_equity=None,
):
    """
    Bridge EV to equity value by reversing net debt and other claims.
    """
    if enterprise_value is None:
        return None
    return (
        enterprise_value
        - (total_debt or 0)
        - (minority_interest or 0)
        - (preferred_equity or 0)
        + (cash or 0)
    )


def equity_value_per_share(equity_value, shares_outstanding):
    """
    Convert equity value to per-share value.
    """
    if equity_value is None or not shares_outstanding:
        return None
    try:
        return equity_value / shares_outstanding
    except Exception:
        return None



def compute_wacc(market_cap, total_debt, beta, risk_free_rate,
                 market_risk_premium, interest_expense, tax_rate):
    """
    Weighted‑Average Cost of Capital (after tax).
    All percentage inputs are **decimals** (0.05 for 5 %).
    """
    try:
        # ---------- cost of equity ----------
        if beta is None:
            beta = 1.0
            print("[WARN] Beta unavailable – defaulting to 1.0")
        if risk_free_rate is None or market_risk_premium is None:
            print("[ERROR] Missing Rf or MRP – cannot compute WACC")
            return None
        cost_of_equity = risk_free_rate + beta * market_risk_premium

        # ---------- cost of debt ----------
        if total_debt and interest_expense:
            cost_of_debt = interest_expense / total_debt
        else:
            cost_of_debt = 0.0
            print("[WARN] Debt or interest expense missing – assuming cost_of_debt = 0")

        # ---------- capital weights ----------
        market_cap = market_cap or 0.0
        total_debt = total_debt or 0.0
        v = market_cap + total_debt
        if v == 0:
            print("[ERROR] Market value of capital is zero – cannot compute WACC")
            return None
        we, wd = market_cap / v, total_debt / v

        tax_rate = _safe_pct(tax_rate) or 0.0

        wacc = we * cost_of_equity + wd * cost_of_debt * (1 - tax_rate)

        print(f"[LOG]  WACC = {we:.2%}×{cost_of_equity:.3f}  +  "
              f"{wd:.2%}×{cost_of_debt:.3f}×(1‑{tax_rate:.2%})  =  {wacc:.4f}")
        return wacc
    except Exception as e:
        print(f"[ERROR] compute_wacc: {e}")
        return None


def calculate_dcf(fcf_list, wacc, terminal_value=None, exit_multiple=None):
    """
    Calculate Enterprise Value using the Discounted Cash Flow (DCF) method.

    Parameters:
        fcf_list (list of float): Forecasted Free Cash Flow for n future periods.
        wacc (float): Weighted Average Cost of Capital (as a decimal, e.g., 0.08 for 8%).
        terminal_value (float): Explicit terminal value (optional).
        exit_multiple (float): Optional exit multiple to estimate terminal value
                               from the final period's FCF.

    Returns:
        float: Enterprise Value (EV) as per DCF, or None if an error occurs.
    """
    print(f"\n[LOG] Starting calculate_dcf(...) with parameters:")
    print(f"      fcf_list={fcf_list}, wacc={wacc}, terminal_value={terminal_value}, exit_multiple={exit_multiple}")

    try:
        n = len(fcf_list)
        print(f"[LOG] Number of forecast periods (n) = {n}")

        present_value = 0.0

        # Discount each period's FCF to present value
        for t, fcf in enumerate(fcf_list, start=1):
            discounted = fcf / ((1 + wacc) ** t)
            present_value += discounted
            print(f"[LOG]  Year {t}: FCF={fcf}, Discount factor={(1+wacc)**t:.4f}, "
                  f"Discounted FCF={discounted:.4f}, Running PV={present_value:.4f}")

        if exit_multiple is not None:
            try:
                terminal_value = exit_multiple * fcf_list[-1]
                print(f"[LOG]  Using exit multiple for terminal value: {terminal_value}")
            except Exception as e:
                print(f"[ERROR] Exit multiple terminal value failed: {e}")
                terminal_value = None

        if terminal_value is not None:
            pv_terminal = terminal_value / ((1 + wacc) ** n)
            print(f"[LOG]  Present Value of Terminal Value={pv_terminal:.4f}")
        else:
            pv_terminal = 0.0
            print("[LOG]  Terminal value is None; setting present value of terminal to 0.0")

        enterprise_value = present_value + pv_terminal
        print(f"[LOG] Final Enterprise Value (DCF)={enterprise_value:.4f}")
        return enterprise_value

    except Exception as e:
        print(f"[ERROR] Exception in calculate_dcf: {e}")
        return None


def calculate_ddm(dividend_series, cost_of_equity):
    """
    Calculate Value per Share using the Dividend Discount Model (finite series).

    Parameters:
        dividend_series (list of float): Forecasted dividends for future periods.
        cost_of_equity (float): Required return on equity (as a decimal).

    Returns:
        float: Value per share estimated by summing the discounted dividends.
    """
    print(f"\n[LOG] Starting calculate_ddm(...) with parameters:")
    print(f"      dividend_series={dividend_series}, cost_of_equity={cost_of_equity}")

    try:
        value = 0.0
        for t, dividend in enumerate(dividend_series, start=1):
            discounted_div = dividend / ((1 + cost_of_equity) ** t)
            value += discounted_div
            print(f"[LOG]  Period {t}: Dividend={dividend}, Discount factor={(1+cost_of_equity)**t:.4f}, "
                  f"Discounted={discounted_div:.4f}, Running total={value:.4f}")
        print(f"[LOG] Final DDM Value={value:.4f}")
        return value
    except Exception as e:
        print(f"[ERROR] Exception in calculate_ddm: {e}")
        return None


def calculate_ddm_constant(dividend_next, growth_rate, cost_of_equity):
    """
    Calculate the Value per Share using the Constant Growth (Gordon) Model.

    Parameters:
        dividend_next (float): Expected dividend in the next period.
        growth_rate (float): Constant dividend growth rate (as a decimal).
        cost_of_equity (float): Required return on equity (as a decimal).

    Returns:
        float: Value per share according to the Gordon Model, or None if the cost of equity is not greater than growth.
    """
    print(f"\n[LOG] Starting calculate_ddm_constant(...) with parameters:")
    print(f"      dividend_next={dividend_next}, growth_rate={growth_rate}, cost_of_equity={cost_of_equity}")

    try:
        if cost_of_equity <= growth_rate:
            print("[ERROR] Cost of equity must be greater than growth rate for a valid constant-growth DDM.")
            return None
        value = dividend_next / (cost_of_equity - growth_rate)
        print(f"[LOG] Final Gordon Model Value per share={value:.4f}")
        return value
    except Exception as e:
        print(f"[ERROR] Exception in calculate_ddm_constant: {e}")
        return None


def calculate_eva(nopat, invested_capital, wacc):
    """
    Calculate Economic Value Added (EVA).

    Parameters:
        nopat (float): Net Operating Profit After Taxes.
        invested_capital (float): Total invested capital.
        wacc (float): Weighted Average Cost of Capital (as a decimal).

    Returns:
        float: EVA, calculated as NOPAT minus the capital charge.
    """
    print(f"\n[LOG] Starting calculate_eva(...) with parameters:")
    print(f"      nopat={nopat}, invested_capital={invested_capital}, wacc={wacc}")

    try:
        eva = nopat - (invested_capital * wacc)
        print(f"[LOG]  Computed EVA={eva:.4f} (NOPAT - (Invested_Capital*WACC))")
        return eva
    except Exception as e:
        print(f"[ERROR] Exception in calculate_eva: {e}")
        return None


def relative_valuation(metric_value, multiple):
    """
    Calculate a relative valuation measure based on a given multiple.

    For example:
        - EV/EBITDA: enterprise_value = EBITDA * (EV/EBITDA multiple)
        - P/E: price = net_income * (P/E multiple)
        - P/FCF, P/B, etc.

    Parameters:
        metric_value (float): The financial metric value (e.g., EBITDA, Net Income, FCF, Book value).
        multiple (float): The relevant industry multiple.

    Returns:
        float: The value estimated from the multiple or None if an error occurs.
    """
    print(f"\n[LOG] Starting relative_valuation(...) with parameters:")
    print(f"      metric_value={metric_value}, multiple={multiple}")

    try:
        if metric_value is None:
            print("[ERROR] Provided metric value is None for relative valuation.")
            return None
        valuation = metric_value * multiple
        print(f"[LOG]  Computed valuation={valuation} (metric_value * multiple)")
        return valuation
    except Exception as e:
        print(f"[ERROR] Exception in relative_valuation: {e}")
        return None
    
def relative_multiple(metric_value, valuation):
    """
    Calculate the multiple implied by a valuation and a metric.

    Parameters:
        metric_value (float): The financial metric value (e.g., EBITDA, Net Income, FCF, Book value).
        valuation (float): The valuation (e.g., EV for EV/EBITDA, equity value for P/E).

    Returns:
        float: The value estimated from the multiple or None if an error occurs.
    """
    print(f"\n[LOG] Starting relative_multiple(...) with parameters:")
    print(f"      metric_value={metric_value}, valuation={valuation}")

    try:
        if metric_value in (None, 0):
            print("[ERROR] Provided metric value is None for relative valuation.")
            return None
        multiple = valuation / metric_value 
        print(f"[LOG]  Computed multiple={multiple} (valuation / metric_value)")
        return multiple
    except Exception as e:
        print(f"[ERROR] Exception in relative_multiple: {e}")
        return None


def scenario_analysis_dcf(base_fcf, wacc, terminal_value=None, exit_multiple=None,
                          upside_modifier=0.1, downside_modifier=-0.1):
    """
    Perform scenario analysis for the DCF valuation by adjusting the base FCF projections.

    Parameters:
        base_fcf (list of float): Base forecast of free cash flows.
        wacc (float): Weighted Average Cost of Capital.
        terminal_value (float): Explicit terminal value (optional).
        exit_multiple (float): Optional exit multiple for terminal value.
        upside_modifier (float): Percentage increase (decimal) to apply for the upside scenario.
        downside_modifier (float): Percentage change (decimal) for the downside scenario.

    Returns:
        dict: A dictionary with keys "base_case", "upside_case", and "downside_case" containing the respective EVs.
    """
    print(f"\n[LOG] Starting scenario_analysis_dcf(...) with parameters:")
    print(f"      base_fcf={base_fcf}, wacc={wacc}, terminal_value={terminal_value}, "
          f"exit_multiple={exit_multiple}, upside_modifier={upside_modifier}, downside_modifier={downside_modifier}")

    try:
        print("[LOG]  Calculating base_case DCF...")
        base_value = calculate_dcf(base_fcf, wacc, terminal_value=terminal_value, exit_multiple=exit_multiple)

        print("[LOG]  Generating adjusted FCF for upside and downside scenarios...")
        adjusted_upside_fcf = []
        adjusted_downside_fcf = []

        for cf in base_fcf:
            try:
                up_val = cf * (1 + upside_modifier)
                down_val = cf * (1 + downside_modifier)
                adjusted_upside_fcf.append(up_val)
                adjusted_downside_fcf.append(down_val)
                print(f"[LOG]   Base FCF={cf}, Upside FCF={up_val}, Downside FCF={down_val}")
            except Exception as inner_e:
                print(f"[ERROR] Error applying modifier to cash flow {cf}: {inner_e}")
                adjusted_upside_fcf.append(cf)
                adjusted_downside_fcf.append(cf)

        print("[LOG]  Calculating upside_case DCF...")
        upside_value = calculate_dcf(adjusted_upside_fcf, wacc, terminal_value=terminal_value, exit_multiple=exit_multiple)

        print("[LOG]  Calculating downside_case DCF...")
        downside_value = calculate_dcf(adjusted_downside_fcf, wacc, terminal_value=terminal_value, exit_multiple=exit_multiple)

        results = {
            "base_case": base_value,
            "upside_case": upside_value,
            "downside_case": downside_value
        }
        print(f"[LOG]  Scenario Analysis Results: {results}")
        return results

    except Exception as e:
        print(f"[ERROR] Exception in scenario_analysis_dcf: {e}")
        return None


def scenario_analysis_eva(base_nopat, base_invested_capital, wacc,
                          nopat_modifier_up=0.1, nopat_modifier_down=-0.1,
                          capital_modifier_up=0.05, capital_modifier_down=-0.05):
    """
    Perform a basic scenario analysis for Economic Value Added (EVA).

    The analysis makes simple adjustments to NOPAT and invested capital:
      - In the upside scenario, NOPAT increases and capital is assumed to decline modestly.
      - In the downside scenario, NOPAT decreases and invested capital increases modestly.

    Parameters:
        base_nopat (float): Base NOPAT.
        base_invested_capital (float): Base invested capital.
        wacc (float): Weighted Average Cost of Capital.
        nopat_modifier_up (float): Percent change in NOPAT for the upside scenario.
        nopat_modifier_down (float): Percent change in NOPAT for the downside scenario.
        capital_modifier_up (float): Percent change in invested capital for the upside scenario.
        capital_modifier_down (float): Percent change in invested capital for the downside scenario.

    Returns:
        dict: A dictionary with keys "base_case", "upside_case", and "downside_case" containing the respective EVA values.
    """
    print(f"\n[LOG] Starting scenario_analysis_eva(...) with parameters:")
    print(f"      base_nopat={base_nopat}, base_invested_capital={base_invested_capital}, wacc={wacc}, "
          f"nopat_modifier_up={nopat_modifier_up}, nopat_modifier_down={nopat_modifier_down}, "
          f"capital_modifier_up={capital_modifier_up}, capital_modifier_down={capital_modifier_down}")

    try:
        print("[LOG]  Calculating base_case EVA...")
        base_eva = calculate_eva(base_nopat, base_invested_capital, wacc)

        print("[LOG]  Generating upside scenario inputs...")
        upside_nopat = base_nopat * (1 + nopat_modifier_up)
        upside_capital = base_invested_capital * (1 + capital_modifier_down)
        print(f"[LOG]   Upside NOPAT={upside_nopat}, Upside InvestedCapital={upside_capital}")

        print("[LOG]  Generating downside scenario inputs...")
        downside_nopat = base_nopat * (1 + nopat_modifier_down)
        downside_capital = base_invested_capital * (1 + capital_modifier_up)
        print(f"[LOG]   Downside NOPAT={downside_nopat}, Downside InvestedCapital={downside_capital}")

        print("[LOG]  Calculating upside_case EVA...")
        upside_eva = calculate_eva(upside_nopat, upside_capital, wacc)

        print("[LOG]  Calculating downside_case EVA...")
        downside_eva = calculate_eva(downside_nopat, downside_capital, wacc)

        results = {
            "base_case": base_eva,
            "upside_case": upside_eva,
            "downside_case": downside_eva
        }
        print(f"[LOG]  EVA Scenario Analysis Results: {results}")
        return results

    except Exception as e:
        print(f"[ERROR] Exception in scenario_analysis_eva: {e}")
        return None


# -------------------------------------------------------------------
# Optional: include a basic test routine at the bottom
# -------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Testing Valuation Functions with Detailed Logging ===\n")

    # Example DCF calculation using the perpetual growth method
    print("\n[TEST] DCF Calculation (Perpetual Growth)...")
    base_fcf = [100, 110, 120, 130, 140]  # Example free cash flows over 5 periods
    wacc = 0.08
    dcf_value = calculate_dcf(base_fcf, wacc, exit_multiple=10.0)
    print(f"\n[TEST RESULT] DCF Enterprise Value (Base): {dcf_value}\n")

    # Scenario analysis on DCF
    print("[TEST] DCF Scenario Analysis...")
    dcf_scenarios = scenario_analysis_dcf(base_fcf, wacc, exit_multiple=10.0)
    print("[TEST RESULT] DCF Scenario Analysis:")
    print(dcf_scenarios)

    # Example DDM (finite series)
    print("\n[TEST] Finite Dividend Discount Model...")
    dividends = [2.0, 2.1, 2.2, 2.3, 2.4]
    cost_equity = 0.10
    ddm_value = calculate_ddm(dividends, cost_equity)
    print(f"\n[TEST RESULT] DDM Value per Share (Finite Series): {ddm_value}\n")

    # Example constant growth DDM (Gordon Model)
    print("[TEST] Constant Growth DDM (Gordon Model)...")
    dividend_next = 2.0
    growth_rate = 0.03
    ddm_constant_value = calculate_ddm_constant(dividend_next, growth_rate, cost_equity)
    print(f"\n[TEST RESULT] DDM Value per Share (Constant Growth): {ddm_constant_value}\n")

    # Example EVA calculation
    print("[TEST] EVA Calculation...")
    nopat = 150.0
    invested_capital = 1000.0
    eva_value = calculate_eva(nopat, invested_capital, wacc)
    print(f"\n[TEST RESULT] EVA: {eva_value}\n")

    # Relative valuation example: Using an EV/EBITDA multiple
    print("[TEST] Relative Valuation (EV/EBITDA example)...")
    ebitda = 120.0
    ev_ebitda_multiple = 10.0
    relative_ev = relative_valuation(ebitda, ev_ebitda_multiple)
    print(f"\n[TEST RESULT] Relative Enterprise Value (EV/EBITDA): {relative_ev}\n")

    # Scenario analysis for EVA
    print("[TEST] EVA Scenario Analysis...")
    eva_scenarios = scenario_analysis_eva(nopat, invested_capital, wacc)
    print("[TEST RESULT] EVA Scenario Analysis:")
    print(eva_scenarios)
