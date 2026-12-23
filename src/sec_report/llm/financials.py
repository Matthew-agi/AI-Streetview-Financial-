import os
import math
import requests
from datetime import datetime
from typing import Optional
import json
from .compat import post_chat_completion

OPENAI_BASE_URL = "https://api.openai.com/v1/chat/completions"
HYPERBOLIC_BASE_URL = "https://api.hyperbolic.xyz/v1/chat/completions"
CONTEXT_WINDOW_TOKENS = 131000
TOKEN_SAFETY_MARGIN = 1024
CHARS_PER_TOKEN_EST = 3.5
MARKDOWN_STYLE_NOTE = (
    "Output must be in Markdown (.md). Use Markdown headings and lists where appropriate. "
    "Do not use HTML."
)
MODE_FINDINGS = "findings"
MODE_FRAMING = "framing"

def _resolve_base_url() -> str:
    return (
        os.getenv("LLM_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or os.getenv("HYPERBOLIC_BASE_URL")
        or OPENAI_BASE_URL
    )

def _resolve_model(base_url: str, default_model: str) -> str:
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
    return model

def _estimate_message_tokens(messages) -> int:
    total_chars = 0
    for msg in messages:
        content = msg.get("content", "")
        if not isinstance(content, str):
            try:
                content = json.dumps(content, default=str)
            except Exception:
                content = str(content)
        total_chars += len(content)
        total_chars += 20
    return math.ceil(total_chars / CHARS_PER_TOKEN_EST)

def _apply_token_budget(payload: dict) -> None:
    token_key = "max_tokens"
    requested = payload.get(token_key)
    if requested is None:
        token_key = "max_completion_tokens"
        requested = payload.get(token_key)
    if requested is None:
        return
    messages = payload.get("messages", [])
    est_input = _estimate_message_tokens(messages)
    max_allowed = CONTEXT_WINDOW_TOKENS - est_input - TOKEN_SAFETY_MARGIN
    if max_allowed < 1:
        raise RuntimeError(
            f"Prompt too long for context window {CONTEXT_WINDOW_TOKENS}. "
            f"Estimated input tokens {est_input}, safety margin {TOKEN_SAFETY_MARGIN}."
        )
    if requested > max_allowed:
        print(
            f"[WARN] Reducing max_tokens from {requested} to {max_allowed} to stay within context window."
        )
        payload[token_key] = max_allowed


BASE_URL = _resolve_base_url()
MODEL = _resolve_model(BASE_URL, "o3")

def generate_investment_report(
    ticker: str,
    ltm_percentile: float,
    script_output: str,
    auth_token: str,
    thesis: str = "",
    novel_insight: str = "",
    mode: str = MODE_FINDINGS,
    exec_summary: str = "",
    findings_pack: str = "",
    model: str = MODEL,
    base_url: str = BASE_URL,
    temperature: float = 0.5,
    top_p: float = 0.9,
    max_tokens: int = 50000
):
    """
    Generates an investment report using the hyperbolic.xyz chat completions endpoint.

    Parameters:
    -----------
    ticker : str
        The stock ticker of the company being analyzed (e.g. 'GOOG').
    ltm_percentile : float
        The percentile of the company's LTM stock price (e.g. 95.0).
    script_output : str
        The text you captured from your main script's print statements 
        (business description, competitor metrics, etc.).
    auth_token : str
        The Bearer token for the hyperbolic.xyz API authorization.
    model : str
        Model identifier, defaults to 'deepseek-ai/DeepSeek-R1'.
    base_url : str
        The URL endpoint for the chat completions, defaults to 'https://api.hyperbolic.xyz/v1/chat/completions'.
    temperature : float
        The sampling temperature, defaults to 0.5.
    top_p : float
        The nucleus sampling parameter, defaults to 0.9.
    max_tokens : int
        Maximum tokens in the generated response, defaults to 8192.

    Returns:
    --------
    dict
        The parsed JSON response from the API if successful, or an error message if something goes wrong.
    """
    date = datetime.now().strftime("%Y-%m-%d")

    # 1) Build the prompt text using the placeholders.
    if mode == MODE_FRAMING:
        prompt_text = (
            f"You are preparing the FINAL FRAMING for the Financial Analysis section of an institutional-quality fundamental equity report on {ticker}, "
            f"dated {date}. {ticker}'s current stock price places it at the {ltm_percentile} percentile relative to its Last Twelve Months (LTM) range.\n\n"
            f"{MARKDOWN_STYLE_NOTE}\n\n"
            "You are given a section Findings Pack and the Executive Summary. Your task is to synthesize implications, "
            "align with the Executive Summary and thesis, and provide section-level framing. Do NOT restate raw findings; "
            "focus on interpretation, implications, and coherence.\n\n"
            "Output format (use these headings):\n"
            "#### Professional Commentary & Strategic Insights\n"
            "#### Further Verification & Inquiry\n"
            "#### Section Summary (Aligned to Executive Summary)\n\n"
            "Integrate visuals directly into the narrative. Place chart calls inline immediately after the paragraph they support. "
            "Do not create a standalone visuals section.\n\n"
            "Chart Calls (optional, only if a chart adds clarity). Use one of:\n"
            "Line({...}), MultiLine({...}), Bar({...}), Scatter({...}), Histogram({...}), Waterfall({...}), Heatmap({...}), Pie({...})\n"
            "Use JSON objects with these keys:\n"
            "- title, x_label, y_label, caption (optional)\n"
            "- Line: x, y\n"
            "- MultiLine: series: [{name, x, y}]\n"
            "- Bar: labels, values OR series: [{name, values}], stacked (optional)\n"
            "- Scatter: points: [{x, y, label, group, color}] OR groups: [{name, points, color}] OR x, y, labels; optional trendline: true and show_r2: true\n"
            "- Waterfall: steps: [{label, value, type: start|change|total}] OR labels + values\n"
            "- Heatmap: x_labels, y_labels, values (2D); optional value_map for text labels\n"
            "- Pie: labels, values\n\n"
            "Example:\n"
            "MultiLine({\"title\":\"Revenue vs EBITDA\",\"x_label\":\"Year\",\"y_label\":\"USD (bn)\","
            "\"series\":[{\"name\":\"Revenue\",\"x\":[2023,2024,2025],\"y\":[383.3,391.0,416.2]},"
            "{\"name\":\"EBITDA\",\"x\":[2023,2024,2025],\"y\":[125.3,134.9,144.4]}]})\n\n"
            "Waterfall({\"title\":\"EPS Walk 2025\",\"x_label\":\"Step\",\"y_label\":\"EPS (USD)\","
            "\"steps\":[{\"label\":\"Reported EPS\",\"value\":23.49,\"type\":\"start\"},"
            "{\"label\":\"Pre-tax Growth\",\"value\":4.70,\"type\":\"change\"},"
            "{\"label\":\"Tax Headwind\",\"value\":-4.18,\"type\":\"change\"},"
            "{\"label\":\"Pro-forma EPS\",\"value\":24.01,\"type\":\"total\"}]})\n\n"
            "Constraints:\n"
            "- No new facts beyond the Findings Pack.\n"
            "- Keep the summary concise and investment-relevant.\n\n"
            f"Executive Summary:\n{exec_summary}\n\n"
            f"Findings Pack:\n{findings_pack}\n\n"
            f"Thesis: '{thesis}'\n"
            f"Novel Insight: '{novel_insight}'\n"
        )
    else:
        prompt_text = (
            f"You are preparing the FINDINGS PACK for the Financial Analysis section of an institutional-quality fundamental equity report on {ticker}, "
            f"dated {date}. {ticker}'s current stock price places it at the {ltm_percentile} percentile relative to its Last Twelve Months (LTM) range.\n\n"
            f"{MARKDOWN_STYLE_NOTE}\n\n"
            "Task: Produce a fact-only Findings Pack. No recommendations, no conclusions, no thesis. "
            "Only use information provided below or reasonable, clearly labeled inference from it.\n\n"
            "Output format (use these headings):\n"
            "#### 1. Historical Financial Performance\n"
            "#### 2. Ratio Analysis and Competitive Benchmarking\n"
            "#### 3. Capital Allocation Effectiveness\n\n"
            f"Below is detailed historical financial data for {ticker} and its competitors:\n\n"
            f"{script_output}\n"
        )


    # 2) Construct the request payload
    data = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a financial analyst helping to develop the basis of a report "
                    "for a research organization looking to invest in prospective companies."
                )
            },
            {
                "role": "user",
                "content": prompt_text
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p
    }
    _apply_token_budget(data)

    # 3) Construct headers
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {auth_token}"
    }

    # 4) Make the request
    try:
        response = post_chat_completion(base_url, headers, data, timeout=120)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        return {"error": f"Network/API error occurred: {e}"}

    # 5) Parse the JSON
    try:
        return response.json()
    except Exception as e:
        return {"error": f"Failed to parse JSON response: {e}"}

def generate_valuation_section(
    ticker: str,
    script_output: str,
    auth_token: str,
    thesis: str = "",
    novel_insight: str = "",
    mode: str = MODE_FINDINGS,
    exec_summary: str = "",
    findings_pack: str = "",
    model: str = MODEL,
    base_url: str = BASE_URL,
    temperature: float = 0.5,
    top_p: float = 0.9,
    max_tokens: int = 50000
):
    """
    Generates the Valuation section of an institutional-quality investment report
    using the hyperbolic.xyz chat completions endpoint.
    
    This function uses a specialized prompt that includes:
    - Company financial data (including primary and competitor info)
    - Current stock data
    - Current valuation data for the primary company and competitors
    - Detailed guidelines for Intrinsic Valuation Methods, Relative Valuation, and Scenario Analysis.
    
    Parameters:
    -----------
    ticker : str
        The stock ticker of the company being analyzed (e.g. 'GOOG').
    script_output : str
        The text from your main script's print statements containing
        financial data, competitor data, stock info, etc.
    auth_token : str
        The Bearer token for the hyperbolic.xyz API authorization.
    model : str
        Model identifier, defaults to 'deepseek-ai/DeepSeek-R1'.
    base_url : str
        The URL endpoint for the chat completions, defaults to 'https://api.hyperbolic.xyz/v1/chat/completions'.
    temperature : float
        The sampling temperature, defaults to 0.5.
    top_p : float
        The nucleus sampling parameter, defaults to 0.9.
    max_tokens : int
        Maximum tokens in the generated response, defaults to 100000.

    Returns:
    --------
    dict
        The parsed JSON response from the API if successful, or an error message if something goes wrong.
    """
    date = datetime.now().strftime("%Y-%m-%d")

    # Build the valuation-specific prompt text
    if mode == MODE_FRAMING:
        prompt_text = (
            f"You are preparing the FINAL FRAMING for the Valuation section (Section 6) of an institutional-quality fundamental equity report on {ticker}, "
            f"dated {date}.\n\n"
            f"{MARKDOWN_STYLE_NOTE}\n\n"
            "You are given a Findings Pack and the Executive Summary. Your task is to synthesize implications, "
            "state the most likely valuation scenario, and align conclusions to the Executive Summary. "
            "Do NOT restate raw calculations.\n\n"
            "Output format (use these headings):\n"
            "#### Valuation Implications\n"
            "#### Scenario Weighting & Most Likely Case\n"
            "#### Section Summary (Aligned to Executive Summary)\n\n"
            "Integrate visuals directly into the narrative. Place chart calls inline immediately after the paragraph they support. "
            "Do not create a standalone visuals section.\n\n"
            "Chart Calls (optional, only if a chart adds clarity). Use one of:\n"
            "Line({...}), MultiLine({...}), Bar({...}), Scatter({...}), Histogram({...}), Heatmap({...})\n"
            "Use JSON objects with these keys:\n"
            "- title, x_label, y_label, caption (optional)\n"
            "- Bar: labels, values OR series: [{name, values}], stacked (optional)\n"
            "- Scatter: points: [{x, y, label, group, color}] OR groups: [{name, points, color}] OR x, y, labels; optional trendline: true and show_r2: true\n"
            "- Heatmap: x_labels, y_labels, values (2D)\n\n"
            "Example:\n"
            "Bar({\"title\":\"Peer EV/EBITDA\",\"x_label\":\"Company\",\"y_label\":\"EV/EBITDA\","
            "\"labels\":[\"AAPL\",\"MSFT\",\"GOOG\"],\"values\":[28.2,30.7,17.4]})\n\n"
            "Scatter({\"title\":\"EV/EBITDA vs EBITDA Margin\",\"x_label\":\"EBITDA Margin (%)\",\"y_label\":\"EV/EBITDA\","
            "\"points\":[{\"x\":32,\"y\":28,\"label\":\"AAPL\"},{\"x\":38,\"y\":31,\"label\":\"MSFT\"},{\"x\":29,\"y\":17,\"label\":\"GOOG\"}],"
            "\"trendline\":true,\"show_r2\":true})\n\n"
            "Heatmap({\"title\":\"RL EBIT Sensitivity (2030E)\",\"x_labels\":[\"45%\",\"50%\",\"55%\",\"60%\",\"65%\"],"
            "\"y_labels\":[\"25%\",\"30%\",\"35%\"],"
            "\"values\":[[1.2,2.8,4.1,5.0,5.6],[2.0,3.6,5.2,6.1,7.0],[2.7,4.4,6.0,7.2,8.4]],"
            "\"x_label\":\"Market Share\",\"y_label\":\"Hardware GM\"})\n\n"
            f"Executive Summary:\n{exec_summary}\n\n"
            f"Findings Pack:\n{findings_pack}\n\n"
            f"Thesis: '{thesis}'\n"
            f"Novel Insight: '{novel_insight}'\n"
        )
    else:
        prompt_text = (
            f"You are preparing the FINDINGS PACK for the Valuation section (Section 6) of an institutional-quality fundamental equity report on {ticker}, "
            f"dated {date}.\n\n"
            f"{MARKDOWN_STYLE_NOTE}\n\n"
            "Task: Produce a fact-only Findings Pack. No recommendations or conclusions. "
            "Only use information provided below or reasonable, clearly labeled inference from it.\n\n"
            "Output format (use these headings):\n"
            "#### Intrinsic Valuation Methods (DCF, DDM, EVA)\n"
            "#### Relative Valuation (Multiples)\n"
            "#### Scenario Analysis (Base/Upside/Downside)\n\n"
            f"Below is relevant data from our analysis pipeline:\n\n"
            f"{script_output}\n"
        )

    # Construct the request payload
    data = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a financial analyst helping to develop the Valuation section "
                    "for a research organization evaluating companies for potential investment."
                )
            },
            {
                "role": "user",
                "content": prompt_text
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p
    }
    _apply_token_budget(data)

    # Construct headers
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {auth_token}"
    }

    # Make the request with error handling
    try:
        response = post_chat_completion(base_url, headers, data, timeout=120)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Network/API error occurred while generating Valuation section: {e}")
        # Return an error but allow code to continue
        return {"error": f"Network/API error occurred: {e}"}

    # Parse the JSON response
    try:
        return response.json()
    except Exception as e:
        print(f"[ERROR] Failed to parse JSON response for Valuation section: {e}")
        # Return an error but allow code to continue
        return {"error": f"Failed to parse JSON response: {e}"}
    
def generate_risks_and_catalysts_section(
    ticker: str,
    script_output: str,
    macro_data: str,
    sec_10k_section_1: str,
    auth_token: str,
    thesis: str = "",
    novel_insight: str = "",
    mode: str = MODE_FINDINGS,
    exec_summary: str = "",
    findings_pack: str = "",
    model: str = MODEL,
    base_url: str = BASE_URL,
    temperature: float = 0.5,
    top_p: float = 0.9,
    max_tokens: int = 50000
):
    """
    Generates Section 7: Investment Risks and Catalysts of an institutional-quality
    fundamental equity report, referencing:
      - The company's prior sections and financial data
      - Competitor data
      - Macro environment data
      - Section 1 of the SEC 10-K filing (for any mentions of regulatory or compliance risks)
    
    Parameters
    ----------
    ticker : str
        The stock ticker symbol of the company (e.g., 'GOOG').
    script_output : str
        The text captured from your main script’s print statements, containing
        previously generated sections, company and competitor data, etc.
    macro_data : str
        The textual or structured output from macro_data_analysis.py (or similar),
        containing macroeconomic indicators and discussion.
    sec_10k_section_1 : str
        The text of Section 1 of the SEC 10-K filing. This typically contains
        references to the company’s business, risk factors, or environment.
        Note: We are currently limiting “Regulatory Risk” discussion to what is identified
        in the 10-K, rather than exploring broader regulatory intelligence.
    auth_token : str
        Your Bearer token for authorization to the hyperbolic.xyz API endpoint.
    model : str, optional
        The model identifier to use (default is 'deepseek-ai/DeepSeek-R1').
    base_url : str, optional
        The URL for the chat completions endpoint (default: 'https://api.hyperbolic.xyz/v1/chat/completions').
    temperature : float, optional
        Sampling temperature (default: 0.5).
    top_p : float, optional
        Nucleus sampling parameter (default: 0.9).
    max_tokens : int, optional
        The maximum number of tokens to generate (default: 100000).

    Returns
    -------
    dict
        The parsed JSON response from the R1 API, or an error dict if an exception occurs.
    """

    date = datetime.now().strftime("%Y-%m-%d")

    # Build the prompt for Section 7: Investment Risks and Catalysts.
    # We specifically note that we are focusing on:
    #  - Company-Specific Risks
    #  - Macroeconomic Risks
    #  - Regulatory Risks (limited to 10-K)
    #  - ESG Risks
    #  - Key Catalysts
    # The user wants a robust, professional discussion referencing prior data, macro conditions, competitor environment, etc.
    # We are intentionally forgoing any deeper regulatory references aside from what appears in the 10-K risk disclosures.
    if mode == MODE_FRAMING:
        prompt_text = (
            f"You are preparing the FINAL FRAMING for 'Section 7: Investment Risks and Catalysts' of an institutional-quality fundamental equity report on {ticker}, "
            f"dated {date}.\n\n"
            f"{MARKDOWN_STYLE_NOTE}\n\n"
            "You are given a Findings Pack and the Executive Summary. Your task is to prioritize risks, "
            "highlight which catalysts matter most, and align with the Executive Summary and thesis. "
            "Do NOT restate raw lists.\n\n"
            "Output format (use these headings):\n"
            "#### Top Risks (Prioritized)\n"
            "#### Key Catalysts (Prioritized)\n"
            "#### Section Summary (Aligned to Executive Summary)\n\n"
            f"Executive Summary:\n{exec_summary}\n\n"
            f"Findings Pack:\n{findings_pack}\n\n"
            f"Thesis: '{thesis}'\n"
            f"Novel Insight: '{novel_insight}'\n"
        )
    else:
        prompt_text = (
            f"You are preparing the FINDINGS PACK for 'Section 7: Investment Risks and Catalysts' of an institutional-quality fundamental equity report on {ticker}, "
            f"dated {date}.\n\n"
            f"{MARKDOWN_STYLE_NOTE}\n\n"
            "Task: Produce a fact-only Findings Pack. No prioritization, no conclusions. "
            "Only use information provided below or reasonable, clearly labeled inference from it.\n\n"
            "Output format (use these headings):\n"
            "#### Company-Specific Risks\n"
            "#### Macroeconomic Risks\n"
            "#### Regulatory Risks (10-K only)\n"
            "#### ESG Risks\n"
            "#### Catalysts\n\n"
            "PRIOR REPORT SECTIONS, FINANCIAL & COMPETITOR DATA:\n"
            f"{script_output}\n\n"
            "MACROECONOMIC Analysis:\n"
            f"{macro_data}\n\n"
            "SECTION 1 OF SEC 10-K FILING:\n"
            f"{sec_10k_section_1}\n\n"
        )

    # Build the request payload
    data = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a financial analyst constructing the Investment Risks and Catalysts section "
                    "for a comprehensive equity research report. Provide a structured, professional narrative."
                )
            },
            {
                "role": "user",
                "content": prompt_text
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p
    }
    _apply_token_budget(data)

    # Build headers
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {auth_token}"
    }

    # Make the API request
    try:
        response = post_chat_completion(base_url, headers, data, timeout=120)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        # Print error but continue code execution
        print(f"[ERROR] Network/API error occurred while generating Risks & Catalysts section: {e}")
        return {"error": f"Network/API error occurred: {e}"}

    # Parse JSON response
    try:
        return response.json()
    except Exception as e:
        print(f"[ERROR] Failed to parse JSON response for Risks & Catalysts section: {e}")
        return {"error": f"Failed to parse JSON response: {e}"}

def generate_porters_five_forces_analysis(
    ticker: str,
    script_output: str,
    macro_data: str,
    auth_token: str,
    thesis: str = "",
    novel_insight: str = "",
    mode: str = MODE_FINDINGS,
    exec_summary: str = "",
    findings_pack: str = "",
    model: str = MODEL,
    base_url: str = BASE_URL,
    temperature: float = 0.5,
    top_p: float = 0.9,
    max_tokens: int = 50000
):
    """
    Generates a dedicated Porter's Five Forces Analysis section for a given company (ticker),
    referencing data from your script and the macro environment. The output is specifically
    tailored for institutional-quality equity research.

    Parameters
    ----------
    ticker : str
        The stock ticker symbol of the company (e.g., 'GOOG').
    script_output : str
        Text or data from your main analysis script (company financials, competitor data, etc.).
    macro_data : str
        Macroeconomic analysis that could impact each of the five forces.
    auth_token : str
        Bearer token for authorization to the hyperbolic.xyz API.
    thesis : str, optional
        A short statement of your investment thesis to subtly guide the analysis.
    novel_insight : str, optional
        A unique or under-appreciated point that you’d like weaved into the narrative.
    model : str, optional
        The model identifier for the LLM. Defaults to 'deepseek-ai/DeepSeek-R1'.
    base_url : str, optional
        Endpoint for your LLM. Defaults to 'https://api.hyperbolic.xyz/v1/chat/completions'.
    temperature : float, optional
        Sampling temperature for text generation. Defaults to 0.5.
    top_p : float, optional
        Nucleus sampling parameter. Defaults to 0.9.
    max_tokens : int, optional
        Maximum tokens in the LLM response. Defaults to 50000.

    Returns
    -------
    dict
        The parsed JSON response from the API if successful, or a dict with an "error" key
        in case of a network or JSON parsing issue.

    Notes
    -----
    - This function echoes your style of including prompt_text and building a JSON payload
      for the LLM, then returning the parsed response or an error dict.
    - Error handling uses print statements so that the code can continue on other tasks if
      an exception occurs.
    """

    date = datetime.now().strftime("%Y-%m-%d")

    # Craft the specialized prompt
    if mode == MODE_FRAMING:
        prompt_text = (
            f"You are preparing the FINAL FRAMING for Porter's Five Forces for {ticker}, dated {date}.\n\n"
            f"{MARKDOWN_STYLE_NOTE}\n\n"
            "You are given a Findings Pack and the Executive Summary. Your task is to synthesize the five forces into "
            "investment implications and align with the Executive Summary and thesis. Do NOT restate the full findings.\n\n"
            "Output format (use these headings):\n"
            "#### Synthesis of Industry Structure\n"
            "#### Investment Implications\n"
            "#### Section Summary (Aligned to Executive Summary)\n\n"
            "Integrate visuals directly into the narrative. Place chart calls inline immediately after the paragraph they support. "
            "Do not create a standalone visuals section.\n\n"
            "Chart Calls (optional, only if a chart adds clarity). Use one of:\n"
            "Heatmap({...}), Scatter({...}), Bar({...})\n"
            "Use JSON objects with these keys:\n"
            "- title, x_label, y_label, caption (optional)\n"
            "- Heatmap: x_labels, y_labels, values (2D); optional value_map for text labels\n"
            "- Scatter: points: [{x, y, label, group, color}] OR groups: [{name, points, color}] OR x, y, labels; optional trendline: true and show_r2: true\n\n"
            "Example:\n"
            "Heatmap({\"title\":\"Five Forces Summary\",\"x_labels\":[\"Force\"],"
            "\"y_labels\":[\"New Entrants\",\"Suppliers\",\"Buyers\",\"Substitutes\",\"Rivalry\"],"
            "\"values\":[[\"Low\"],[\"Medium\"],[\"Low-Med\"],[\"Medium\"],[\"High\"]],"
            "\"value_map\":{\"Low\":1,\"Low-Med\":2,\"Medium\":3,\"High\":4},"
            "\"caption\":\"Qualitative intensity mapping\"})\n\n"
            f"Executive Summary:\n{exec_summary}\n\n"
            f"Findings Pack:\n{findings_pack}\n\n"
            f"Thesis: '{thesis}'\n"
            f"Novel Insight: '{novel_insight}'\n"
        )
    else:
        prompt_text = (
            f"You are preparing the FINDINGS PACK for Porter's Five Forces for {ticker}, dated {date}.\n\n"
            f"{MARKDOWN_STYLE_NOTE}\n\n"
            "Task: Produce a fact-only Findings Pack. No conclusions or investment implications. "
            "Only use information provided below or reasonable, clearly labeled inference from it.\n\n"
            "Output format (use these headings):\n"
            "#### Threat of New Entrants\n"
            "#### Bargaining Power of Suppliers\n"
            "#### Bargaining Power of Buyers\n"
            "#### Threat of Substitutes\n"
            "#### Rivalry Among Existing Competitors\n\n"
            "Internal data (company financials, competitor information, strategic insights, market positioning):\n"
            f"{script_output}\n\n"
            "Macroeconomic data impacting industry dynamics:\n"
            f"{macro_data}\n"
        )

    # Build the request payload
    data = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a financial analyst creating a specialized Porter's Five Forces section "
                    "for an equity research report. Provide a structured, authoritative discussion "
                    "based on the data provided."
                )
            },
            {
                "role": "user",
                "content": prompt_text
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p
    }
    _apply_token_budget(data)

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {auth_token}"
    }

    # Make the request with error handling
    try:
        response = post_chat_completion(base_url, headers, data, timeout=120)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Network/API error occurred while generating Porter's Five Forces analysis: {e}")
        return {"error": f"Network/API error occurred: {e}"}

    # Parse the JSON response
    try:
        return response.json()
    except Exception as e:
        print(f"[ERROR] Failed to parse JSON response for Porter's Five Forces analysis: {e}")
        return {"error": f"Failed to parse JSON response: {e}"}

    
def generate_industry_and_competitive_section(
    ticker: str,
    script_output: str,
    macro_data: str,
    auth_token: str,
    thesis: str = "",
    novel_insight: str = "",
    mode: str = MODE_FINDINGS,
    exec_summary: str = "",
    findings_pack: str = "",
    model: str = MODEL,
    base_url: str = BASE_URL,
    temperature: float = 0.5,
    top_p: float = 0.9,
    max_tokens: int = 50000
):
    """
    Generates a comprehensive Industry and Competitive Analysis section of an 
    institutional-quality equity research report for the given ticker. It references:
      - Detailed internal script output (company, competitors, financial data)
      - Macroeconomic data
      - Industry frameworks (e.g., Porter’s Five Forces, SWOT, TAM/SAM/SOM)
      - Regulatory considerations

    Parameters
    ----------
    ticker : str
        The stock ticker symbol of the company (e.g., 'GOOG').
    script_output : str
        The textual output captured from your analysis script containing
        financials, competitor data, and any relevant notes or tables.
    macro_data : str
        The textual or structured output from the macro analysis, containing 
        macroeconomic metrics and commentary.
    auth_token : str
        Bearer token for authorization with the hyperbolic.xyz API.
    model : str, optional
        Model identifier, default 'deepseek-ai/DeepSeek-R1'.
    base_url : str, optional
        The URL endpoint for the chat completions, default 'https://api.hyperbolic.xyz/v1/chat/completions'.
    temperature : float, optional
        Sampling temperature (0 to 2 range). Defaults to 0.5 for balanced output.
    top_p : float, optional
        Nucleus sampling parameter. Defaults to 0.9.
    max_tokens : int, optional
        Maximum number of tokens to generate. Default is 100000.

    Returns
    -------
    dict
        The parsed JSON response from the R1 API. If an error occurs, returns:
            {
                "error": "<error message>"
            }

    Notes
    -----
    - This function follows a similar structure to the existing generate_* functions,
      calling the R1 model with an Industry and Competitive Analysis-specific prompt.
    - In case of network or JSON parsing errors, the function returns a dictionary
      with an "error" key but lets the rest of your script continue running.
    """

    date = datetime.now().strftime("%Y-%m-%d")

    # Build the prompt for a thorough Industry & Competitive Analysis, referencing
    # script_output (company/competitor data) and macro_data as needed.
    # Incorporates frameworks such as Porter’s Five Forces, competitor SWOT/benchmarking, 
    # market sizing (TAM, SAM, SOM), regulatory and macro factors, and so forth.
    
    if mode == MODE_FRAMING:
        prompt_text = (
            f"You are preparing the FINAL FRAMING for the Industry & Competitive Analysis section for {ticker}, dated {date}.\n\n"
            f"{MARKDOWN_STYLE_NOTE}\n\n"
            "You are given a Findings Pack and the Executive Summary. Your task is to synthesize competitive positioning, "
            "highlight strategic implications, and align with the Executive Summary and thesis. Do NOT restate raw findings.\n\n"
            "Output format (use these headings):\n"
            "#### Strategic Positioning & Competitive Implications\n"
            "#### Regulatory/Structural Implications\n"
            "#### Section Summary (Aligned to Executive Summary)\n"
            "#### Outstanding Questions / Next Research\n\n"
            "Integrate visuals directly into the narrative. Place chart calls inline immediately after the paragraph they support. "
            "Do not create a standalone visuals section.\n\n"
            "Chart Calls (optional, only if a chart adds clarity). Use one of:\n"
            "Line({...}), MultiLine({...}), Bar({...}), Scatter({...}), Histogram({...}), Pie({...})\n"
            "Use JSON objects with these keys:\n"
            "- title, x_label, y_label, caption (optional)\n"
            "- Bar: labels, values OR series: [{name, values}], stacked (optional)\n"
            "- Line: x, y\n\n"
            "Example:\n"
            "Bar({\"title\":\"Market Share (Illustrative)\",\"x_label\":\"Company\",\"y_label\":\"Share (%)\","
            "\"labels\":[\"AAPL\",\"MSFT\",\"GOOG\"],\"values\":[20,25,15]})\n\n"
            "Pie({\"title\":\"Global Smartphone Share 2025\",\"labels\":[\"Samsung\",\"Apple\",\"Xiaomi\",\"Oppo\",\"Vivo\",\"Others\"],"
            "\"values\":[21,20,13,11,9,26]})\n\n"
            f"Executive Summary:\n{exec_summary}\n\n"
            f"Findings Pack:\n{findings_pack}\n\n"
            f"Thesis: '{thesis}'\n"
            f"Novel Insight: '{novel_insight}'\n"
        )
    else:
        prompt_text = (
            f"You are preparing the FINDINGS PACK for the Industry & Competitive Analysis section for {ticker}, dated {date}.\n\n"
            f"{MARKDOWN_STYLE_NOTE}\n\n"
            "Task: Produce a fact-only Findings Pack. No conclusions or investment implications. "
            "Only use information provided below or reasonable, clearly labeled inference from it.\n\n"
            "Output format (use these headings):\n"
            "#### I. Industry Structure and Methodology\n"
            "#### II. Competitor Analysis and Company Positioning\n"
            "#### III. Industry Growth Trends, Market Sizing, and Outlook\n"
            "#### IV. Regulatory and Legal Considerations\n"
            "#### V. Explicit Industry Data and Visualizations\n\n"
            "Data from analysis pipeline:\n"
            f"{script_output}\n\n"
            "Macroeconomic analysis:\n"
            f"{macro_data}\n"
        )

    # Construct the request payload
    data = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a financial analyst helping to develop a comprehensive Industry "
                    "and Competitive Analysis section for an equity research report. Please "
                    "adhere to high institutional standards."
                )
            },
            {
                "role": "user",
                "content": prompt_text
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p
    }
    _apply_token_budget(data)

    # Build headers
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {auth_token}"
    }

    # Make the API request
    try:
        response = post_chat_completion(base_url, headers, data, timeout=120)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        # Print error but continue code execution
        print(f"[ERROR] Network/API error occurred while generating Industry & Competitive Analysis: {e}")
        return {"error": f"Network/API error occurred: {e}"}

    # Parse JSON response
    try:
        return response.json()
    except Exception as e:
        print(f"[ERROR] Failed to parse JSON response for Industry & Competitive Analysis: {e}")
        return {"error": f"Failed to parse JSON response: {e}"}
    
def generate_management_and_governance_section(
    ticker: str,
    filing_8k: str,
    def_14a_filing: str,
    form_4_filing: str,
    auth_token: str,
    thesis: str = "",
    novel_insight: str = "",
    mode: str = MODE_FINDINGS,
    exec_summary: str = "",
    findings_pack: str = "",
    model: str = MODEL,
    base_url: str = BASE_URL,
    temperature: float = 0.5,
    top_p: float = 0.9,
    max_tokens: int = 50000
):
    """
    Generates a comprehensive 'Management and Governance' section of an institutional-quality
    equity research report using the R1 model, specifically referencing relevant content 
    from 8-K filings and DEF 14A filings. The function follows detailed expert-level guidelines 
    on evaluating executive competence, incentive alignment, insider ownership, corporate 
    governance, and more.

    Parameters
    ----------
    ticker : str
        The stock ticker symbol of the company (e.g., 'GOOG').

    filing_8k : str
        The text/content of the 8-K filing relevant to the company's management updates,
        leadership changes, or other governance-related events.

    def_14a_filing : str
        The text/content of the DEF 14A proxy filing that typically contains detailed 
        information on executive compensation, board composition, and governance matters.

    auth_token : str
        Bearer token for authorization with the hyperbolic.xyz API.

    model : str, optional
        The model identifier to use (default 'deepseek-ai/DeepSeek-R1').

    base_url : str, optional
        The URL endpoint for the chat completions (default: 'https://api.hyperbolic.xyz/v1/chat/completions').

    temperature : float, optional
        Sampling temperature (default: 0.5).

    top_p : float, optional
        Nucleus sampling parameter (default: 0.9).

    max_tokens : int, optional
        The maximum number of tokens to generate (default: 100000).

    Returns
    -------
    dict
        The parsed JSON response from the R1 API if successful, or a dict with an "error" key 
        in case of network or JSON parsing issues.

    Notes
    -----
    This function draws on the guidelines for constructing a thorough Management and 
    Governance section, explicitly evaluating:
      - Executive leadership quality
      - Compensation structures and incentive alignment
      - Insider ownership and trading
      - Board of Directors quality and independence
      - Corporate governance policies
      - Frequently overlooked governance details (succession planning, cross-board affiliations, etc.)
      - Additional sources (e.g., ISS, Glass Lewis), and methods to fill information gaps
    while leveraging the provided 8-K and DEF 14A content.
    """

    date = datetime.now().strftime("%Y-%m-%d")

    # Guidelines (condensed from user prompt) for constructing the Management & Governance section
    # We include them directly in the user prompt so the model can incorporate them.
    guidelines_text = (
        "Detailed Expert-Level Answer: Constructing a Comprehensive Management and Governance Section\n"
        "A thorough Management and Governance section is critical for institutional-quality fundamental equity analysis. "
        "This requires explicitly evaluating executive competence, incentive alignment, insider ownership, governance "
        "standards, and broader leadership performance, leveraging a variety of authoritative sources beyond standard "
        "company filings.\n\n"

        "Below is a meticulously detailed breakdown of necessary dimensions, evaluation criteria, "
        "additional sources, and frequently overlooked areas to ensure the highest analytical standards. Only cite information that has been provided, general knowledge or information inferred from what is provided.\n\n"

        "I. Essential Dimensions and Criteria for Management Evaluation\n"
        "A. Executive Leadership Quality and Historical Track Record\n"
        "   - Executive Tenure and Stability\n"
        "   - Experience and Expertise\n"
        "   - Decision-Making and Strategic Execution\n\n"
        "B. Executive Compensation and Incentive Alignment\n"
        "   - Compensation Composition and Trends\n"
        "   - Alignment with Performance Metrics\n\n"
        "C. Insider Ownership and Trading Activity\n"
        "   - Insider Ownership Levels\n"
        "   - Insider Trading History\n\n"
        "D. Board of Directors Quality and Independence\n"
        "   - Board Composition\n"
        "   - Governance Track Record\n\n"

        "II. Corporate Governance Practices and Risk Management\n"
        "   - Governance Structure and Compliance\n"
        "   - Risk Management Policies and Oversight\n\n"

        "III. Primary and Supplementary Data Sources\n"
        "   - SEC Filings (10-K, Proxy Statements)\n"
        "   - Company IR materials\n"
        "   - Independent Governance Databases (ISS, Glass Lewis, etc.)\n"
        "   - News Archives\n\n"

        "IV. Often Overlooked or Unaddressed Items\n"
        "   - Corporate Culture and Ethical Leadership\n"
        "   - Leadership Succession Planning\n"
        "   - Cross-Board Affiliations and Potential Conflicts\n\n"

        "V. Recommended Methods for Filling Information Gaps\n"
        "   - Deep Background Checks in News Archives\n"
        "   - Expert Networks (GLG, AlphaSights, etc.)\n"
        "   - Employee and Industry Insider Perspectives\n\n"

        "Example Structured Section Outline:\n"
        "Management and Governance\n"
        "1. Executive Leadership Assessment\n"
        "2. Compensation and Incentive Structures\n"
        "3. Insider Ownership and Trading Activity\n"
        "4. Board Quality, Independence, and Governance Standards\n"
        "5. Risk Management and Compliance\n"
        "6. Overlooked or Additional Governance Considerations\n"
        "7. Outstanding Questions and Further Investigation Needs\n\n"

    )

    # Build the prompt text by referencing the 8-K and DEF 14A filings, plus the guidelines.
    if mode == MODE_FRAMING:
        prompt_text = (
            f"You are preparing the FINAL FRAMING for the Management and Governance section for {ticker}, dated {date}.\n\n"
            f"{MARKDOWN_STYLE_NOTE}\n\n"
            "You are given a Findings Pack and the Executive Summary. Your task is to assess leadership quality, "
            "alignment, and governance risk implications, and align with the Executive Summary and thesis. "
            "Do NOT restate raw findings.\n\n"
            "Output format (use these headings):\n"
            "#### Leadership Quality & Incentive Alignment (Implications)\n"
            "#### Governance Risk Implications\n"
            "#### Section Summary (Aligned to Executive Summary)\n"
            "#### Outstanding Questions / Next Research\n\n"
            f"Executive Summary:\n{exec_summary}\n\n"
            f"Findings Pack:\n{findings_pack}\n\n"
            f"Thesis: '{thesis}'\n"
            f"Novel Insight: '{novel_insight}'\n"
        )
    else:
        prompt_text = (
            f"You are preparing the FINDINGS PACK for the Management and Governance section for {ticker}, dated {date}.\n\n"
            f"{MARKDOWN_STYLE_NOTE}\n\n"
            "Task: Produce a fact-only Findings Pack. No conclusions or investment implications. "
            "Only use information provided below or reasonable, clearly labeled inference from it.\n\n"
            "Output format (use these headings):\n"
            "#### Executive Leadership (Facts)\n"
            "#### Compensation & Incentive Structures (Facts)\n"
            "#### Insider Ownership & Trading (Facts)\n"
            "#### Board Composition & Independence (Facts)\n"
            "#### Governance Policies & Risk Oversight (Facts)\n\n"
            "8-K excerpts:\n"
            f"{filing_8k}\n\n"
            "DEF 14A excerpts:\n"
            f"{def_14a_filing}\n\n"
            "Form 4 excerpts:\n"
            f"{form_4_filing}\n\n"
            "Guidelines for structure:\n"
            f"{guidelines_text}\n"
        )

    # Construct the request payload
    data = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a financial analyst constructing a comprehensive Management and Governance section "
                    "for a high-quality equity research report. Follow best practices for thoroughness and clarity."
                )
            },
            {
                "role": "user",
                "content": prompt_text
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p
    }
    _apply_token_budget(data)

    # Build headers
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {auth_token}"
    }

    try:
        response = post_chat_completion(base_url, headers, data, timeout=120)
        # DEBUG: if it isn’t a 200, dump payload and response body
        if response.status_code != 200:
            print("[DEBUG] management_and_governance payload:")
            print(json.dumps(data, indent=2)[:2000])  # truncate if huge
            print(f"[DEBUG] response.status_code={response.status_code}")
            print("[DEBUG] response.text:")
            print(response.text[:2000])
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print("[ERROR] Network/API error occurred while generating Management & Governance section:", e)
        return {"error": f"Network/API error occurred: {e}"}

    try:
        return response.json()
    except Exception as e:
        print("[ERROR] Failed to parse JSON response for Management & Governance section:", e)
        print("[DEBUG] raw response.text:", response.text)
        return {"error": f"Failed to parse JSON response: {e}"}
    
def generate_executive_summary(
    ticker: str,
    complete_report_text: str,
    auth_token: str,
    thesis: str = "",
    novel_insight: str = "",
    model: str = MODEL,
    base_url: str = BASE_URL,
    temperature: float = 0.5,
    top_p: float = 0.9,
    max_tokens: int = 50000
):
    """
    Generates an Executive Summary for an institutional-quality financial research report.
    This function is designed to read the rest of the completed research report (all sections),
    then produce a concise executive summary containing key insights, financial highlights,
    valuation takeaways, and recommendations. It employs industry-specific jargon and maintains
    the professional tone and structure typical of top-tier sell-side or buy-side equity research.

    Parameters
    ----------
    ticker : str
        The stock ticker symbol for the company (e.g., 'AAPL').

    complete_report_text : str
        The textual content of the entire (or partial) research report that has been
        compiled so far. This includes all relevant sections such as Financial Analysis,
        Valuation, Industry/Competitive Analysis, Risks, Catalysts, etc.

    auth_token : str
        The Bearer token for accessing the hyperbolic.xyz API.

    model : str, optional
        Model identifier to use, by default 'deepseek-ai/DeepSeek-R1'.

    base_url : str, optional
        The chat completions endpoint, by default 'https://api.hyperbolic.xyz/v1/chat/completions'.

    temperature : float, optional
        The sampling temperature for text generation, defaults to 0.5 for moderate creativity.

    top_p : float, optional
        The nucleus sampling parameter, defaults to 0.9.

    max_tokens : int, optional
        Maximum tokens for the generated response, defaults to 100000.

    Returns
    -------
    dict
        The parsed JSON response from the API if successful. Returns a dict with an "error" key
        if a network or JSON parsing error occurs.

    Notes
    -----
    - The function adheres to the same usage pattern as the other R1 generation methods.
    - It catches and prints errors but does not terminate the script on failure.
    - The summary produced should be explicit with industry-specific jargon and provide a
      concise overview of the company's financial standing, valuation assumptions, competitive
      positioning, risk factors, and catalysts, culminating in a succinct conclusion that
      references possible next steps or investment recommendations.
    """

    date = datetime.now().strftime("%Y-%m-%d")

    # Build the prompt for generating the executive summary
    prompt_text = (
        f"You are now tasked with drafting an Executive Summary for an institutional-quality research report on {ticker}, "
        f"dated {date}. Below is the comprehensive FINDINGS PACK compiled thus far (facts only):\n\n"
        f"{MARKDOWN_STYLE_NOTE}\n\n"
        f"{complete_report_text}\n\n"
        "Please distill this information into a professional, concise Executive Summary, ensuring:\n"
        "- A high-level overview of the company's strategic position and core business model\n"
        "- Key highlights from Financial Analysis (revenues, margins, cash flow, capital structure)\n"
        "- Major Valuation takeaways (DCF or multiples, scenario analyses, any indication of mispricing)\n"
        "- Top Risk Factors and Catalysts\n"
        "- Clear references to relevant industry or macro themes using specialized investment terminology (e.g., Beta, WACC, cost synergies, TAM, macro headwinds, yield curves, etc.)\n"
        "- A succinct conclusion summarizing the investment rationale or potential recommendation angle\n\n"
        "Use appropriate industry and financial jargon throughout. The final output should reflect "
        "the standard presentation style of a leading sell-side or buy-side executive summary: "
        "structured paragraphs, tight argumentation, and clarity of insight.\n Only cite information that has been provided, general knowledge or information inferred from what is provided.\n\n"

        f"You are weaving a narrative which includes your thesis: '{thesis}' and novel insight: '{novel_insight}'. This narrative should be obvious but subtle and used to guide your analysis.\n"

    )

    # Construct the request payload
    data = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a financial analyst specialized in creating concise and high-impact executive summaries. "
                    "Produce a top-tier overview highlighting the key aspects of the research report."
                )
            },
            {
                "role": "user",
                "content": prompt_text
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p
    }
    _apply_token_budget(data)

    # Build headers
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {auth_token}"
    }

    # Make the API request with error handling
    try:
        response = post_chat_completion(base_url, headers, data, timeout=120)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Network/API error occurred while generating the Executive Summary: {e}")
        # Return an error dict but continue code execution
        return {"error": f"Network/API error occurred: {e}"}

    # Parse JSON response
    try:
        return response.json()
    except Exception as e:
        print(f"[ERROR] Failed to parse JSON response for the Executive Summary: {e}")
        return {"error": f"Failed to parse JSON response: {e}"}
    
def generate_thesis_and_insight(
    ticker: str,
    script_output: str,
    macro_data: str,
    auth_token: str,
    force_rating: Optional[str] = None,
    model: str = MODEL,
    base_url: str = BASE_URL,
    **kwargs,
):
    date = datetime.now().strftime("%Y-%m-%d")
    force_clause = (f"\nYou MUST assign the rating: **{force_rating.upper()}**. Your insight and thesis should adhere to this mandatory rating.\n"
                    if force_rating else "")
    prompt = (
        f"Using **only** the information provided, craft a concise analytical note on {ticker} "
        f"*in the EXACT markdown template shown below.*\n"
        f"{MARKDOWN_STYLE_NOTE}\n"
        f"The data below is a structured findings pack (facts only). Use it as your sole evidence base.\n"
        f"Do not add, remove, or reorder sections; do not use any other words for the rating.\n"
        F"You are responsible for investing other people's money so be discerning in your decisions and thoughts. Only cite information that has been provided, general knowledge or information inferred from what is provided.\n\n"
        
        f"---\n"
        f"## 1. Novel Insight\n"
        f"<≤ 100 words – something under‑appreciated that * will support or challenge* our thesis. This should be non-obvious but strongly defensible.>\n\n"

        f"## 2. Investment Thesis\n"
        f"<ONE clear sentence>\n\n"
        
        f"## 3. Rating\n"
        f"**<Strong Buy | Buy | Hold | Sell | Strong Sell>**\n\n"
        f"This must adhere to the assigned rating if one exists below."

        f"## 4. Sanity‑Check Assumptions\n"
        f"- A)\n"
        f"- B)\n"
        f"- C)\n"
        f"---\n\n"

        f"{force_clause}"            # e.g. "Rating must be BUY." (optional)
        f"---------------- FINDINGS PACK ---------------\n"
        f"{script_output}\n\n"
        f"----------------  MACRO ANALYSIS -------------\n"
        f"{macro_data}\n"
        f"-----------------------------------------"
    )
    payload = {
        "model": model,
        "messages": [
            {"role":"system","content":"You are a sell side, equity-strategy analyst. You write concise, original, and data‑driven analysis."},
            {"role":"user","content":prompt}
        ],
        "max_tokens": 1500, "temperature":0.7, "top_p":0.9
    }
    _apply_token_budget(payload)
    headers = {"Authorization": f"Bearer {auth_token}",
               "Content-Type": "application/json"}
    response = post_chat_completion(base_url, headers, payload, timeout=120)
    response.raise_for_status()
    return response.json()
