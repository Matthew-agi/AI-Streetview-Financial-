#!/usr/bin/env python
# coding: utf-8

import os
import requests
import json
import re
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
import tiktoken  # for token counting if needed
from ..llm.compat import extract_public_text_from_response
from .http import sec_request_headers

#########################################################################
# 1) Retrieve the DEF 14A Filings JSON
#########################################################################

def get_def14a_filings(ticker, start_date=None, end_date=None):
    """
    Queries the SEC's LATEST/search-index endpoint for the specified ticker,
    looking for form type 'DEF 14A' over the past 5 years by default.
    Returns the JSON response if successful, otherwise None.
    """
    if not end_date:
        end_date = datetime.now().strftime("%Y-%m-%d")
    if not start_date:
        five_years_ago = datetime.now() - timedelta(days=5 * 365)
        start_date = five_years_ago.strftime("%Y-%m-%d")

    form_type = "DEF 14A"
    url = (
        f"https://efts.sec.gov/LATEST/search-index?"
        f"entityName={ticker}"
        f"&filter_forms={form_type}"
        f"&startdt={start_date}"
        f"&enddt={end_date}"
    )
    headers = sec_request_headers()

    try:
        print(f"[INFO] Retrieving {form_type} filings for {ticker} from {start_date} to {end_date} ...")
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Could not retrieve {form_type} filings for {ticker}. Details: {e}")
        return None
    except ValueError as ve:
        print(f"[ERROR] Failed to parse JSON response for {ticker}. Details: {ve}")
        return None

#########################################################################
# 2) Identify the Most Recent DEF 14A Filing
#########################################################################

def parse_most_recent_def14a(filings_json):
    """
    Extracts the most recent DEF 14A filing from the SEC's search-index JSON.
    Returns a dict with:
      {
        "cik": <str>,
        "adsh_no_dashes": <str>,
        "htm_filename": <str>,
        "filing_date": <str>
      }
    Or returns None if parsing fails or data is missing.
    """
    if not filings_json:
        print("[WARN] Filings JSON is empty or None.")
        return None

    try:
        hits = filings_json["hits"]["hits"]
        if not hits:
            print("[WARN] No hits found for DEF 14A.")
            return None

        most_recent = hits[0]
        source = most_recent["_source"]

        ciks = source.get("ciks", [])
        if not ciks:
            print("[WARN] No CIK found in the most recent DEF 14A.")
            return None

        cik = ciks[0].lstrip("0")
        adsh = source["adsh"]
        adsh_no_dashes = adsh.replace("-", "")
        filing_date = source.get("file_date", "N/A")

        _id = most_recent["_id"]
        parts = _id.split(":")
        if len(parts) != 2:
            print(f"[WARN] Unexpected _id format: {_id}")
            return None

        htm_filename = parts[1]

        return {
            "cik": cik,
            "adsh_no_dashes": adsh_no_dashes,
            "htm_filename": htm_filename,
            "filing_date": filing_date
        }
    except (KeyError, IndexError, TypeError) as e:
        print(f"[ERROR] Error parsing filings JSON structure: {e}")
        return None

#########################################################################
# 3) Download the DEF 14A HTML
#########################################################################

def download_def14a_html(cik, adsh_no_dashes, htm_filename):
    """
    Constructs the EDGAR URL for the DEF 14A HTML and downloads it.
    Returns the entire raw HTML text if successful, otherwise None.
    """
    base_url = "https://www.sec.gov/Archives/edgar/data"
    url = f"{base_url}/{cik}/{adsh_no_dashes}/{htm_filename}"

    headers = sec_request_headers()

    try:
        print(f"[INFO] Downloading DEF 14A HTML from: {url}")
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        return response.text
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Could not retrieve DEF 14A HTML from {url}. Details: {e}")
        return None

#########################################################################
# 4) Identify “Largest Headings” to Chunk the DEF14A
#########################################################################

def parse_headings_and_chunk(html_text):
    """
    Parses the HTML to find “largest” headings (via <h1>-<h6> and inline styles)
    and then splits the plain text into chunks from one heading to the next.
    If fewer than 5 headings are detected using the largest fonts, further headings are added.
    
    Returns a list of sections, each with:
      {
         "heading": <str>,
         "approx_size": <float>,
         "content": <str>
      }
    """
    soup = BeautifulSoup(html_text, "html.parser")
    full_text = soup.get_text("\n")
    full_text = re.sub(r"\n\s*\n+", "\n\n", full_text).strip()

    heading_tag_to_size = {
        "h1": 26,
        "h2": 22,
        "h3": 18,
        "h4": 16,
        "h5": 14,
        "h6": 12
    }

    candidates = []

    def find_text_in_full_text(heading_text, start_search=0):
        return full_text.find(heading_text.strip(), start_search)

    def extract_font_size(style_str):
        match = re.search(r"font-size\s*:\s*([\d\.]+)(pt|px)", style_str, re.IGNORECASE)
        if match:
            return float(match.group(1))
        return None

    all_elements = soup.find_all(
        lambda tag: (tag.name in heading_tag_to_size or 
                     (tag.has_attr("style") and "font-size" in tag["style"].lower()))
    )

    search_start = 0
    for elem in all_elements:
        text_content = elem.get_text(strip=True)
        if not text_content:
            continue

        approx_size = 0.0
        if elem.name in heading_tag_to_size:
            approx_size = float(heading_tag_to_size[elem.name])
        if elem.has_attr("style"):
            style_sz = extract_font_size(elem["style"])
            if style_sz and style_sz > approx_size:
                approx_size = style_sz

        if approx_size <= 0:
            continue

        pos = find_text_in_full_text(text_content, search_start)
        if pos == -1:
            continue

        candidates.append({
            "tag": elem.name,
            "size": approx_size,
            "text": text_content,
            "start_idx": pos
        })
        search_start = pos + len(text_content)

    # Sort candidates by size descending, then by start index
    candidates.sort(key=lambda x: (-x["size"], x["start_idx"]))
    sorted_sizes = sorted({c["size"] for c in candidates}, reverse=True)

    chosen = []
    idx_size = 0
    while idx_size < len(sorted_sizes) and len(chosen) < 5:
        current_size = sorted_sizes[idx_size]
        same_size = [c for c in candidates if c["size"] == current_size]
        chosen.extend(same_size)
        idx_size += 1

    chosen.sort(key=lambda x: x["start_idx"])

    sections = []
    for i in range(len(chosen)):
        h = chosen[i]
        next_start = chosen[i+1]["start_idx"] if i+1 < len(chosen) else len(full_text)
        section_text = full_text[h["start_idx"]:next_start].strip()
        sections.append({
            "heading": h["text"],
            "approx_size": h["size"],
            "content": section_text
        })

    return sections

#########################################################################
# 5) LLM Call to Extract “Management & Governance” Info from Each Chunk
#########################################################################

def analyze_governance_chunk(chunk_text):
    """
    Uses the OpenAI Chat Completions API (gpt-4.1-mini) to extract management and governance 
    details from a DEF 14A chunk. Returns the model's response as a plain text string.
    
    The prompt instructs the LLM to focus on:
      - Executive Leadership (positions, tenure, experience, performance, full names, include board members)
      - Compensation & Incentive Structures
      - Insider Ownership & Trading
      - Board Quality, Independence, Governance Standards
      - Risk Management & Compliance
      - Additional Governance Considerations (succession planning, ethics, conflicts)
      - Outstanding Questions or Data Gaps
      
    If the chunk contains no relevant content, the model should return an empty string.
    """
    url = "https://api.openai.com/v1/chat/completions"
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("[ERROR] OPENAI_API_KEY is not set; cannot analyze governance data.")
        return ""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    prompt_instructions = (
        "This is a chunk of text from a DEF 14A. It may or may not contain relevant details. "
        "We want to extract information for an upcoming 'Management & Governance' section of a research report. "
        "Focus on:\n"
        "1. Executive Leadership (tenure, experience, performance, full names, include board members)\n"
        "2. Compensation & Incentive Structures\n"
        "3. Insider Ownership & Trading\n"
        "4. Board Quality, Independence, Governance Standards\n"
        "5. Risk Management & Compliance\n"
        "6. Additional Governance Considerations (succession planning, ethics, conflicts)\n"
        "7. Outstanding Questions or Data Gaps\n\n"
        "If the chunk has no relevant content, return an empty string structure. Skip numbered sections if there is no relevant data. "
        "Otherwise, provide a summary relevant data found. "
        "Include references to roles, names, board committees, share ownership, etc. "
        "Make sure to include both hard data (numerical values) and soft data. "
        "Include all management including direct company and board members. If there are descriptors for any of these individuals then it should be included."
        "Chunk:\n" + chunk_text)
    

    payload = {
        "model": "gpt-4.1-mini",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant with expertise in analyzing SEC proxy statements. "
                    "Parse the management & governance details from the provided chunk."
                )
            },
            {
                "role": "user",
                "content": prompt_instructions
            }
        ],
        "max_tokens": 8192,
        "temperature": 0.0
    }

    try:
        response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=60)
        response.raise_for_status()
        response_json = response.json()
        result_text = ""
        try:
            result_text = extract_public_text_from_response(response_json, default="").strip()
        except Exception as e:
            result_text = ""
        return result_text
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] OpenAI API request failed: {e}")
        return ""
    except ValueError as ve:
        print(f"[ERROR] Failed to parse OpenAI API response JSON: {ve}")
        return ""

#########################################################################
# 6) Consolidated Function: Get Final Consolidated Governance Data for a Ticker
#########################################################################

def get_governance_data(ticker):
    """
    Given a ticker, this function retrieves the most recent DEF 14A filing,
    chunks the document based on the largest headings, processes each chunk through the LLM to extract
    management & governance information, concatenates all responses, and returns the final consolidated output as a string.
    """
    filings_json = get_def14a_filings(ticker)
    if not filings_json:
        return "Error: No DEF 14A filings JSON returned."

    recent_info = parse_most_recent_def14a(filings_json)
    if not recent_info:
        return "Error: Could not locate a recent DEF 14A filing for the ticker."

    print(f"[INFO] Most recent DEF 14A filing found: {recent_info}")

    html_data = download_def14a_html(
        cik=recent_info["cik"],
        adsh_no_dashes=recent_info["adsh_no_dashes"],
        htm_filename=recent_info["htm_filename"]
    )
    if not html_data:
        return "Error: Could not download the DEF 14A HTML."

    sections = parse_headings_and_chunk(html_data)
    if not sections:
        print("[WARN] No large headings discovered. Treating entire document as one chunk.")
        soup = BeautifulSoup(html_data, "html.parser")
        raw_text = soup.get_text("\n")
        raw_text = re.sub(r"\n\s*\n+", "\n\n", raw_text).strip()
        sections = [{"heading": "Entire Document", "approx_size": 0.0, "content": raw_text}]

    all_chunk_responses = []
    for idx, sec in enumerate(sections, start=1):
        print(f"[INFO] Analyzing chunk #{idx} with heading='{sec['heading']}' ...")
        chunk_response = analyze_governance_chunk(sec["content"])
        all_chunk_responses.append(chunk_response.strip())

    final_consolidated_output = "\n\n".join(all_chunk_responses).strip()
    return final_consolidated_output

#########################################################################
# 7) Main: Call the Function and Print the Result
#########################################################################

def main():
    ticker = "AAPL"  # Example ticker; change as needed
    result = get_governance_data(ticker)
    print("\n=== FINAL CONSOLIDATED MANAGEMENT & GOVERNANCE INFORMATION ===\n")
    print(result)
    print("\n================================================================\n")

if __name__ == "__main__":
    main()
