#!/usr/bin/env python3
"""
Script: macro_env_llm_analysis.py
Description: Executes the enhanced macro‑data pipeline, then invokes a large‑language model
(DeepSeek‑R1 via Hyperbolic API) to generate an institutional‑quality **Macro Environment**
section for an equity research report. The script:
  1. Imports and runs `get_macro_metrics()` from `macro_data_analysis_markov.py`.
  2. Builds an expert‑level prompt that embeds the returned macro metrics & regime‑switching
     stress probabilities.
  3. Calls the Hyperbolic `/chat/completions` endpoint and prints the model’s narrative.

Usage (bash):
    export HYPERBOLIC_API_TOKEN="<your‑bearer‑token>"
    python macro_env_llm_analysis.py
"""

import json
import os
import math
from datetime import datetime
from typing import Any, Dict

import requests
from .compat import (
    extract_public_text_from_response,
    post_chat_completion,
)

try:
    from ..macro.data_markov import get_macro_metrics
except ImportError as e:
    print("[ERROR] Failed to import macro_data_analysis_markov – ensure the file is on PYTHONPATH.")
    raise e

# -------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------
OPENAI_BASE_URL = "https://api.openai.com/v1/chat/completions"
HYPERBOLIC_BASE_URL = "https://api.hyperbolic.xyz/v1/chat/completions"
CONTEXT_WINDOW_TOKENS = 131000
TOKEN_SAFETY_MARGIN = 1024
CHARS_PER_TOKEN_EST = 3.5
TEMPERATURE  = 0.4
TOP_P        = 0.9
MAX_TOKENS   = 8192  # we’ll stream a concise macro section, no need for 50k tokens.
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

def _resolve_auth_token(base_url: str) -> str:
    if "openai.com" in base_url:
        token = os.getenv("OPENAI_API_KEY")
        if not token:
            print("[WARNING] OPENAI_API_KEY is not set; API call will fail unless provided.")
        return token
    token = os.getenv("HYPERBOLIC_API_TOKEN")
    if not token:
        print("[WARNING] HYPERBOLIC_API_TOKEN is not set; API call will fail unless provided.")
    return token

BASE_URL = _resolve_base_url()
MODEL = _resolve_model(BASE_URL, "deepseek-ai/DeepSeek-R1")
AUTH_TOKEN = _resolve_auth_token(BASE_URL)

# -------------------------------------------------------------------
# LLM CALLER
# -------------------------------------------------------------------

def generate_macro_environment_section(
    macro_data: Dict[str, Any],
    markov_info: Dict[str, Any],
    auth_token: str,
    mode: str = MODE_FINDINGS,
    exec_summary: str = "",
    findings_pack: str = "",
    model: str = MODEL,
    base_url: str = BASE_URL,
    temperature: float = TEMPERATURE,
    top_p: float = TOP_P,
    max_tokens: int = MAX_TOKENS,
) -> Dict[str, Any]:
    """Call DeepSeek‑R1 to draft the Macro Environment section.

    Parameters
    ----------
    macro_data : dict
        Output from `get_macro_metrics()`; expected keys: 'fred_metrics', 'bls_metrics', 'markov_info'.
    markov_info : dict
        Dict of latest regime‑probability or flag values for each spread.
    auth_token : str
        Bearer token for Hyperbolic API.
    thesis, novel_insight : str, optional
        Optional framing narrative to weave into the analysis.

    Returns
    -------
    dict
        Parsed JSON response (or dict with 'error').
    """

    date = datetime.now().strftime("%Y-%m-%d")

    # Expert‑level guidelines for structuring the Macro section
    guidelines = (
        "Detailed Expert‑Level Answer: Constructing a Comprehensive Macro Environment Section\n"
        "A first‑class Macro section must interpret leading and coincident indicators across growth, inflation, \n"
        "employment, credit, liquidity, policy, and sentiment. Analysts should connect data to forward earnings \n"
        "implications and valuation regimes, highlighting risks, inflection points, and regime probabilities.\n\n"

        "I. Growth Cycle Assessment\n"
        "   - Industrial production, retail sales, cap‑goods orders; YoY trends & Z‑scores.\n"
        "   - Leading composite signals (e.g., Philly Fed New Orders, SAHM rule).\n\n"
        "II. Inflation & Policy\n"
        "   - CPI, PPI, breakevens – momentum & breadth.\n"
        "   - Policy rates vs. neutral; term premium dynamics.\n\n"
        "III. Curve & Credit Stress\n"
        "   - Yield‑curve inversions, Markov stress probabilities (Term‑spread, 30‑10, Copper‑Gold, HB/LV).\n"
        "   - HY OAS, BAA‑10Y spread, financial‑stress indexes.\n\n"
        "IV. Liquidity & Financial Conditions\n"
        "   - Fed balance‑sheet trend, money aggregates, Chicago NFCI.\n\n"
        "V. Labor Market Resilience vs. Deterioration\n"
        "   - Unemployment, initial claims, JOLTS quits‑rate; leading vs. lagging signals.\n\n"
        "VI. Sentiment & Risk‑Appetite Gauges\n"
        "   - HB/LV ratio, VIX, USD, commodities.\n\n"
    )

    # Serialize macro metrics – truncate if huge to avoid prompt blow‑up
    try:
        macro_json = json.dumps(macro_data["fred_metrics"], default=str)[:15000]
    except Exception as e:
        print("[ERROR] Failed to serialize fred_metrics:", e)
        macro_json = "{}"
    try:
        markov_json = json.dumps(markov_info, default=str)[:4000]
    except Exception as e:
        print("[ERROR] Failed to serialize markov_info:", e)
        markov_json = "{}"

    if mode == MODE_FRAMING:
        prompt = (
            f"You are preparing the FINAL FRAMING for the Macro Environment section, dated {date}.\n\n"
            f"{MARKDOWN_STYLE_NOTE}\n\n"
            "You are given a Findings Pack and the Executive Summary. Your task is to synthesize a macro regime call, "
            "market implications, and positioning themes aligned to the Executive Summary. Do NOT restate raw findings.\n\n"
            "Output format (use these headings):\n"
            "#### Regime Call (6–12 months)\n"
            "#### Market & Allocation Implications\n"
            "#### Section Summary (Aligned to Executive Summary)\n\n"
            "Integrate visuals directly into the narrative. Place chart calls inline immediately after the paragraph they support. "
            "Do not create a standalone visuals section.\n\n"
            "Chart Calls (optional, only if a chart adds clarity). Use one of:\n"
            "Line({...}), MultiLine({...}), Bar({...}), Scatter({...}), Histogram({...})\n"
            "Use JSON objects with these keys:\n"
            "- title, x_label, y_label, caption (optional)\n"
            "- Line: x, y\n"
            "- MultiLine: series: [{name, x, y}]\n\n"
            "Example:\n"
            "Line({\"title\":\"10Y Treasury Yield (LTM)\",\"x_label\":\"Month\",\"y_label\":\"Yield (%)\","
            "\"x\":[\"Mar\",\"Jun\",\"Sep\",\"Dec\"],\"y\":[4.1,4.3,4.0,4.2]})\n\n"
            f"Executive Summary:\n{exec_summary}\n\n"
            f"Findings Pack:\n{findings_pack}\n"
        )
    else:
        prompt = (
            f"You are preparing the FINDINGS PACK for the Macro Environment section, dated {date}.\n\n"
            f"{MARKDOWN_STYLE_NOTE}\n\n"
            "Task: Produce a fact-only Findings Pack. No conclusions or positioning. "
            "Only use information provided below or reasonable, clearly labeled inference from it.\n\n"
            "Output format (use these headings):\n"
            "#### Growth Cycle Indicators\n"
            "#### Inflation & Policy Indicators\n"
            "#### Curve & Credit Stress\n"
            "#### Liquidity & Financial Conditions\n"
            "#### Labor Market\n"
            "#### Sentiment & Risk Appetite\n\n"
            "fred_metrics JSON:\n"
            f"{macro_json}\n\n"
            "markov_info JSON:\n"
            f"{markov_json}\n\n"
            "Guidelines:\n"
            f"{guidelines}\n"
        )

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a seasoned macro strategist producing a detailed macro‑economic outlook for professional investors."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p
    }
    _apply_token_budget(payload)

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {auth_token}"
    }

    try:
        print("[INFO] Sending request to Hyperbolic API…")
        resp = post_chat_completion(base_url, headers, payload, timeout=120)
        if resp.status_code != 200:
            print("[DEBUG] Non‑200 response. Status:", resp.status_code)
            print("[DEBUG] Payload preview:", json.dumps(payload)[:1000])
            print("[DEBUG] Response text preview:", resp.text[:1000])
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        print("[ERROR] Network/API error during macro section generation:", e)
        return {"error": str(e)}

    try:
        return resp.json()
    except Exception as e:
        print("[ERROR] Failed to parse JSON response:", e)
        print("[DEBUG] raw response text (truncated):", resp.text[:1000])
        return {"error": f"JSON parse failure: {e}"}

# -------------------------------------------------------------------
# MAIN – orchestrate pipeline & LLM call
# -------------------------------------------------------------------

def main() -> None:
    """Pull macro data, call LLM, print formatted response."""

    print("[INFO] Running enhanced macro‑data pipeline…")
    try:
        macro_results = get_macro_metrics()
    except Exception as e:
        print("[ERROR] Macro data pipeline failed:", e)
        return

    fred_metrics  = macro_results.get("fred_metrics", {})
    markov_info   = macro_results.get("markov_info", {})

    # Basic sanity check
    if not fred_metrics:
        print("[WARNING] fred_metrics is empty – LLM prompt will be thin.")

    print("[INFO] Calling LLM to generate Macro Environment section…")
    llm_resp = generate_macro_environment_section(
        macro_data=macro_results,
        markov_info=markov_info,
        auth_token=AUTH_TOKEN,
    )

    # Pretty‑print model answer (if any)
    content = extract_public_text_from_response(llm_resp, default="")
    if content:
        print("\n=================== GENERATED MACRO ENVIRONMENT SECTION ===================\n")
        print(content)
    else:
        print("[ERROR] LLM response did not contain parseable public text. Full response below:")
        print(json.dumps(llm_resp, indent=2)[:2000])

# -------------------------------------------------------------------

if __name__ == "__main__":
    main()
