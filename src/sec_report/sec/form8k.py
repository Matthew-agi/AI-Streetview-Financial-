#!/usr/bin/env python
# coding: utf-8

import requests
from bs4 import BeautifulSoup
import re
import json
from datetime import datetime, timedelta
from .http import sec_request_headers

################################################################
#      Helper Functions for retrieving 8-K Filings
################################################################

def get_filings(ticker, form_type="8-K", start_date=None, end_date=None):
    """
    Query the SEC's LATEST/search-index endpoint for a given ticker and form type.
    By default, retrieves the last 5 years of the specified form.
    Returns the JSON response if successful, otherwise None.
    """
    # Default to last 5 years if no dates are given
    if not end_date:
        end_date = datetime.now().strftime("%Y-%m-%d")
    if not start_date:
        five_years_ago = datetime.now() - timedelta(days=5*365)
        start_date = five_years_ago.strftime("%Y-%m-%d")

    url = (
        f"https://efts.sec.gov/LATEST/search-index?"
        f"entityName={ticker}"
        f"&filter_forms={form_type}"
        f"&startdt={start_date}"
        f"&enddt={end_date}"
    )
    headers = sec_request_headers()

    try:
        print(f"[INFO] Retrieving {form_type} filings for {ticker} between {start_date} and {end_date} ...")
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        filings_json = response.json()
        return filings_json
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Could not retrieve filings from SEC for ticker {ticker}. Details: {e}")
        return None
    except ValueError as ve:
        print(f"[ERROR] Failed to parse JSON response for ticker {ticker}. Details: {ve}")
        return None

def parse_filing_ids(filings_json):
    """
    From the search-index JSON, parse out the relevant 8-K filing references:
      - CIK (un-zero-padded)
      - ADSH (Accession No.) --> minus dashes becomes 'adsh_no_dashes'
      - The .htm filename from '_id'
      - Filing date

    Returns a list of dicts, each describing one 8-K.
    """
    if not filings_json:
        print("[WARN] Filings JSON is empty or None.")
        return []

    try:
        hits = filings_json["hits"]["hits"]
    except (KeyError, TypeError) as e:
        print(f"[ERROR] Invalid JSON structure. Details: {e}")
        return []

    results = []
    for entry in hits:
        try:
            source = entry["_source"]
            ciks = source.get("ciks", [])
            if not ciks:
                print("[WARN] Skipping an entry with no CIK.")
                continue
            cik = ciks[0].lstrip("0")  # remove leading zeros, e.g. "000789019" -> "789019"

            adsh = source["adsh"]  # e.g. '0000950170-23-054848'
            adsh_no_dashes = adsh.replace("-", "")

            filing_date = source.get("file_date", "N/A")

            # The _id might look like: "0000950170-23-054848:msft-8k-20231024.htm"
            _id = entry["_id"]
            parts = _id.split(":")
            if len(parts) != 2:
                print(f"[WARN] Unexpected _id format, skipping: {_id}")
                continue
            htm_filename = parts[1]  # e.g. "msft-8k-20231024.htm"

            results.append({
                "cik": cik,
                "adsh": adsh,
                "adsh_no_dashes": adsh_no_dashes,
                "htm_filename": htm_filename,
                "filing_date": filing_date
            })
        except Exception as exc:
            print(f"[ERROR] Failed to parse a filing entry: {exc}")
            continue

    return results

def download_8k_html(cik, adsh_no_dashes, htm_filename):
    """
    Construct the EDGAR URL for the 8-K HTML and download it.
    Returns the entire raw HTML text if successful, otherwise None.
    
    We use the same method of URL construction as in the 10-K script:
      https://www.sec.gov/Archives/edgar/data/<cik>/<adsh_no_dashes>/<htm_filename>
    """
    base_url = "https://www.sec.gov/Archives/edgar/data"
    url = f"{base_url}/{cik}/{adsh_no_dashes}/{htm_filename}"

    headers = sec_request_headers()

    try:
        print(f"[INFO] Downloading 8-K HTML from: {url}")
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        return response.text
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Could not retrieve 8-K HTML from {url}. Details: {e}")
        return None

def extract_full_8k_text(html_text):
    """
    For 8-K forms (relatively short compared to 10-Ks), we can simply
    extract the entire textual content. We'll do minimal cleanup.

    If you need to parse items (e.g., Item 1.01, 2.02, etc.), you can adapt
    the GitHub parser snippet. But per the request, we simply return
    the entire text for LLM usage.
    """
    soup = BeautifulSoup(html_text, "html.parser")
    # Convert to plain text
    full_text = soup.get_text()
    # Remove excessive blank lines
    full_text = re.sub(r"\n\s*\n+", "\n\n", full_text)
    return full_text.strip()

def extract_item5_sections(full_text, filing_date):
    """
    Extracts all sections labeled as "Item 5.XX" (where XX are digits) from the
    provided full_text, continuing until the signature block that begins with:
      SIGNATURE  Pursuant to the requirements of the Securities Exchange Act of 1934...
    
    Returns a list of dicts, each containing:
      {
        "filing_date": <string>,
        "item_header": <the exact match for "Item 5.xx">,
        "text": <the item text up until the signature>
      }
    If no Item 5.XX sections are found, returns an empty list.
    """

    # Regex for the signature block
    signature_pattern = re.compile(
        r"SIGNATURE\s+Pursuant\s+to\s+the\s+requirements\s+of\s+the\s+Securities\s+Exchange\s+Act\s+of\s+1934,",
        re.IGNORECASE
    )

    # Regex to find "Item 5.xx"
    item5_pattern = re.compile(r"(Item\s5\.\d+)", re.IGNORECASE)

    # Find signature if present
    signature_match = signature_pattern.search(full_text)
    signature_index = len(full_text)
    if signature_match:
        signature_index = signature_match.start()

    # Find all occurrences of "Item 5.xx"
    items = list(item5_pattern.finditer(full_text))

    results = []
    if not items:
        return results

    # Extract each Item 5.xx block up to next match or signature
    for idx in range(len(items)):
        start_match = items[idx]
        item_header = start_match.group(1)
        start_index = start_match.start()

        # Determine end of this section
        if idx < len(items) - 1:
            next_start = items[idx + 1].start()
            end_index = min(next_start, signature_index)
        else:
            end_index = signature_index

        section_text = full_text[start_index:end_index].strip()
        results.append({
            "filing_date": filing_date,
            "item_header": item_header,
            "text": section_text
        })

    return results

################################################################
#  Function that consolidates everything and returns data object
################################################################

def get_all_item5_data(ticker):
    """
    Given a ticker, this function retrieves all 8-K filings from the last 5 years,
    parses each for any "Item 5.xx" sections, and returns a list of dictionaries
    containing the 'filing_date', 'item_header', and 'text' for each matched section.
    """

    # 1) Retrieve the raw JSON for 8-K filings
    filings_json = get_filings(ticker, form_type="8-K")
    if not filings_json:
        print("[ERROR] No 8-K filings JSON returned.")
        return []  # Return empty

    # 2) Parse out references
    filing_refs = parse_filing_ids(filings_json)
    if not filing_refs:
        print("[ERROR] No valid 8-K filing references found.")
        return []  # Return empty

    print(f"[INFO] Found {len(filing_refs)} total 8-K references for {ticker}.")

    # 3) For each 8-K, retrieve and parse out item 5 sections
    all_item5_data = []
    for idx, ref in enumerate(filing_refs, start=1):
        print(f"\n[INFO] Processing 8-K #{idx} (Accession={ref['adsh']}, Date={ref['filing_date']})")

        html_data = download_8k_html(
            cik=ref["cik"],
            adsh_no_dashes=ref["adsh_no_dashes"],
            htm_filename=ref["htm_filename"]
        )
        if not html_data:
            print("[WARN] Skipping due to download error.")
            continue

        full_text = extract_full_8k_text(html_data)
        if not full_text:
            print("[WARN] 8-K text appears empty.")
            continue

        # Extract item 5 sections from this text
        item5_sections = extract_item5_sections(full_text, ref["filing_date"])
        if item5_sections:
            all_item5_data.extend(item5_sections)
        else:
            print("[INFO] No Item 5.xx sections found in this 8-K.")

    return all_item5_data

################################################################
#                      Demo main()
################################################################

def main():
    ticker = "MSFT"  # Example ticker
    
    # Call our consolidated function
    item5_data = get_all_item5_data(ticker)

    # Output results
    if item5_data:
        print("\n--- ITEM 5.xx SECTIONS COLLECTED ---")
        print(json.dumps(item5_data, indent=2))
    else:
        print("[INFO] No Item 5.xx sections found across all filings.")

if __name__ == "__main__":
    main()
