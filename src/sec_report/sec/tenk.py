import os
import requests
from bs4 import BeautifulSoup
import re
import json
from ..llm.compat import extract_public_text_from_response
from .http import sec_request_headers

def get_filings(ticker, form_type="10-K", start_date="2017-04-01", end_date="2025-04-01"):
    """
    Query the SEC's LATEST/search-index endpoint to get filings for a given ticker.
    Returns the JSON response if successful, otherwise None.
    """
    url = (
        f"https://efts.sec.gov/LATEST/search-index?"
        f"entityName={ticker}"
        f"&filter_forms={form_type}"
        f"&startdt={start_date}"
        f"&enddt={end_date}"
    )
    headers = sec_request_headers()
    
    try:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Could not retrieve filings from SEC for ticker {ticker}. Details: {e}")
        return None
    except ValueError as ve:
        print(f"[ERROR] Failed to parse JSON response for ticker {ticker}. Details: {ve}")
        return None

def get_most_recent_filing_data(filings_json):
    """
    Extract the most recent filing data (CIK, adsh, file date, and file name) from the SEC search-index JSON response.
    Returns a dictionary or None if something goes wrong.
    """
    if not filings_json:
        print("[WARN] Filings JSON is empty or None.")
        return None
    
    try:
        hits = filings_json["hits"]["hits"]
        # The first item in 'hits' is the most recent after sort
        most_recent = hits[0]
        source = most_recent["_source"]
        
        ciks = source.get("ciks", [])
        if not ciks:
            print("[WARN] No CIK found in the most recent filing.")
            return None
        
        cik = ciks[0].lstrip("0")  # remove leading zeros
        adsh = source["adsh"]      # e.g., '0001652044-25-000014'
        filing_date = source.get("file_date", "N/A")  # Extract the filing date

        # The _id format is "0001652044-25-000014:goog-YYYY1231.htm"
        parts = most_recent["_id"].split(":")
        if len(parts) != 2:
            print(f"[WARN] Unexpected _id format: {most_recent['_id']}")
            return None
        
        htm_filename = parts[1]  # e.g., "goog-20241231.htm"

        return {
            "cik": cik,
            "adsh_no_dashes": adsh.replace("-", ""),  # e.g. "000165204425000014"
            "htm_filename": htm_filename,
            "file_date": filing_date  # Added filing date to the returned info
        }
    except (KeyError, IndexError, TypeError) as e:
        print(f"[ERROR] Error parsing filings JSON structure: {e}")
        return None

def download_10k_html(cik, adsh_no_dashes, htm_filename):
    """
    Construct the EDGAR URL for the 10-K HTML and download it.
    Returns the raw HTML text if successful, otherwise None.
    """
    base_url = "https://www.sec.gov/Archives/edgar/data"
    url = f"{base_url}/{cik}/{adsh_no_dashes}/{htm_filename}"
    
    headers = sec_request_headers()
    
    try:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        return response.text
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Could not retrieve 10-K HTML from {url}. Details: {e}")
        return None

def is_toc_like(line: str) -> bool:
    """
    Helper function to identify and filter table of contents-like elements.
    """
    line = line.strip()
    
    # Check for standalone numbers (page numbers)
    if re.match(r"^\d+$", line):
        return True
    
    # Check for typical TOC items
    toc_patterns = [
        r"^ITEM\s*\d+[A-Z]?\.?\s*[A-Z][a-z]",  # Item followed by capitalized word
        r"^Table of Contents$",
        r"^Page\s*\d+$",
        r"Risk Factors",
        r"Cybersecurity",
        r"Unresolved Staff Comments",
        r"^Part\s+[IVX]+$"  # Part I, Part II, etc.
    ]
    
    if any(re.search(pattern, line, re.IGNORECASE) for pattern in toc_patterns):
        return True
    
    # Check for lines that are too short to be content (likely TOC entries)
    # But avoid filtering out section headers
    if len(line) < 30 and not re.match(r"^[A-Z][a-z]+(\s+[A-Z][a-z]+){0,3}$", line):
        return True
        
    return False

def extract_item1_text(html_text):
    """
    Find the *largest* match from 'Item 1. Business' to 'Item 2. Properties'
    so we skip any table-of-contents references. Then do additional cleanup to remove 
    short lines that might be leftover from the TOC.
    """
    # First try the enhanced approach
    enhanced_text = _enhanced_extract_item1_text(html_text)
    if enhanced_text:
        return enhanced_text
    
    # Fall back to the original approach if enhanced fails
    soup = BeautifulSoup(html_text, "html.parser")
    full_text = soup.get_text("\n")

    text_upper = full_text.upper()
    part1_index = text_upper.find("PART I")
    if part1_index == -1:
        part1_index = 0

    relevant_text = full_text[part1_index:]

    pattern = re.compile(r"(?is)Item\s*1\.?\s*Business(.*?)Item\s*2\.?\s*Properties")
    matches = pattern.findall(relevant_text)

    if not matches:
        print("[WARN] No matches for 'Item 1. Business' to 'Item 2. Properties'.")
        return None

    largest_match = max(matches, key=len)
    item1_section = largest_match.strip()

    lines = item1_section.splitlines()
    
    original_is_toc_like = lambda line: (
        re.match(r"^\d+$", line.strip()) or
        re.match(r"^Item\s*1A\.*", line.strip(), flags=re.IGNORECASE) or
        re.match(r"^Item\s*\d+[A-Z]?.*", line.strip(), flags=re.IGNORECASE) or
        "Risk Factors" in line or "Cybersecurity" in line
    )

    filtered = [ln for ln in lines if not original_is_toc_like(ln)]
    cleaned_text = "\n".join(filtered).strip()
    return cleaned_text

def _enhanced_extract_item1_text(html_text):
    """
    Enhanced auxiliary function to extract Item 1 text that better handles
    various HTML structures while maintaining compatibility with original function.
    """
    soup = BeautifulSoup(html_text, "html.parser")
    
    # STRATEGY 0: Try the div-based IBM format first (10-Ks with div elements and style attributes)
    div_based_text = _try_extract_div_structure(soup)
    if div_based_text:
        return div_based_text
    
    # STRATEGY 1: Find all potential Item 1 headers
    potential_headers = []
    
    # Look in headings, paragraphs, spans and divs
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "p", "span", "div"]):
        if hasattr(tag, 'text') and re.search(r"^\s*ITEM\s*1\.?\s*BUSINESS", tag.text.strip(), re.IGNORECASE):
            potential_headers.append(tag)
        # Also check for "Item 1. Business:" format (with colon)
        elif hasattr(tag, 'text') and re.search(r"^\s*ITEM\s*1\.?\s*BUSINESS\s*:", tag.text.strip(), re.IGNORECASE):
            potential_headers.append(tag)
    
    # If we found headers, analyze them to pick the likely actual section (not TOC)
    if potential_headers:
        print(f"[INFO] Found {len(potential_headers)} potential Item 1 headers")
        
        # Score each potential header
        scored_headers = []
        for i, header in enumerate(potential_headers):
            score = 0
            
            # Check if this appears to be in a TOC
            parent = header.parent
            siblings = list(parent.find_all(recursive=False)) if parent else []
            
            # If nearby siblings contain Item 2, 3, etc., it's likely a TOC
            nearby_siblings = []
            if parent:
                for sib in parent.find_all(recursive=False):
                    if sib.name == header.name and hasattr(sib, 'text'):
                        nearby_siblings.append(sib.text)
            
            toc_patterns = [r"Item\s*\d+[A-Z]?", r"Table of Contents"]
            is_toc_like_element = any(re.search(pattern, str(parent), re.IGNORECASE) for pattern in toc_patterns)
            
            # Check if nearby siblings suggest this is a TOC
            toc_sibling_count = sum(1 for sib in nearby_siblings if 
                                  any(re.search(pattern, sib, re.IGNORECASE) for pattern in toc_patterns))
            
            # Lower score for TOC-like elements
            if is_toc_like_element:
                score -= 10
            if toc_sibling_count > 1:
                score -= toc_sibling_count * 2
            
            # Look for style attributes suggesting it's a section header
            if header.has_attr('style'):
                style = header['style']
                if 'bold' in style or 'font-weight' in style or 'font-weight:700' in style:
                    score += 5
                if 'font-size' in style and any(size in style for size in ['12pt', '14pt', '16pt']):
                    score += 3
                # IBM style with text-align:center
                if 'text-align:center' in style:
                    score += 2
            
            # Check direct styling tags
            if header.find('b') or header.find('strong'):
                score += 5
                
            # Check for styled span elements inside
            for span in header.find_all('span'):
                if span.has_attr('style'):
                    style = span['style']
                    if 'bold' in style or 'font-weight' in style or 'font-weight:700' in style:
                        score += 4
            
            # Check if it's an ID match
            if header.has_attr('id') and any(id_text in header['id'].lower() for id_text in ['item1', 'business']):
                score += 10
            
            # Check the surrounding content - real sections have substantial content after them
            next_siblings_text = []
            current = header.next_sibling
            sibling_text_length = 0
            sibling_count = 0
            
            while current and sibling_count < 10:
                if hasattr(current, 'text') and current.text.strip():
                    sibling_text = current.text.strip()
                    next_siblings_text.append(sibling_text)
                    sibling_text_length += len(sibling_text)
                    sibling_count += 1
                current = current.next_sibling
            
            # Real sections have more content following them
            score += min(10, sibling_text_length // 100)
            
            # Check position in document - real section typically after TOC
            # Get approximate position in document (0-1 scale)
            all_tags = list(soup.find_all())
            if all_tags:
                position = all_tags.index(header) / len(all_tags) if header in all_tags else 0
                # Prefer headers that appear later (after TOC, which is usually early)
                if 0.1 <= position <= 0.4:  # Typical range for main content start
                    score += 5
            
            scored_headers.append((header, score, i))
        
        # Sort by score (highest first), then by position in document
        scored_headers.sort(key=lambda x: (-x[1], x[2]))
        
        # Use the highest scoring header
        if scored_headers:
            best_header = scored_headers[0][0]
            print(f"[INFO] Selected best Item 1 header with score {scored_headers[0][1]}")
            
            # Extract content from this point until Item 2
            content = []
            item2_found = False
            current = best_header
            
            # Include the header itself
            if hasattr(best_header, 'text') and best_header.text.strip():
                content.append(best_header.text.strip())
            
            # Then start processing siblings
            current = best_header.next_sibling
            
            while current and not item2_found:
                # Check if we've reached Item 2
                if hasattr(current, 'text') and re.search(r"^\s*ITEM\s*2\.?\s*PROPERTIES", 
                                                           current.text.strip(), re.IGNORECASE):
                    item2_found = True
                    break
                
                # Otherwise add the text
                if hasattr(current, 'text') and current.text.strip():
                    content.append(current.text.strip())
                
                current = current.next_sibling
            
            if content:
                # Often there's a "General" or "Overview" heading right after Item 1
                # Keep the content but format nicely
                result_text = "\n".join(content)
                
                # Clean up any repeated newlines
                result_text = re.sub(r"\n{3,}", "\n\n", result_text)
                
                # If we found Item 2 as a boundary, we can be confident
                if item2_found:
                    print("[INFO] Successfully extracted Item 1 content bounded by Item 2")
                    return result_text
                else:
                    # If we didn't find Item 2, still return what we have but with a warning
                    print("[WARN] Extracted Item 1 content without finding Item 2 boundary")
                    return result_text
    
    # STRATEGY 2: If we haven't returned yet, try to find Item 1 and Item 2 in the full text
    full_text = soup.get_text("\n")
    
    # Find all occurrences of Item 1. Business (including with colon)
    item1_patterns = [
        r"(?i)ITEM\s*1\.?\s*BUSINESS",
        r"(?i)ITEM\s*1\.?\s*BUSINESS\s*:"
    ]
    
    item1_matches = []
    for pattern in item1_patterns:
        item1_matches.extend(list(re.finditer(pattern, full_text)))
    
    # Find all occurrences of Item 2. Properties (including with colon)
    item2_patterns = [
        r"(?i)ITEM\s*2\.?\s*PROPERTIES",
        r"(?i)ITEM\s*2\.?\s*PROPERTIES\s*:"
    ]
    
    item2_matches = []
    for pattern in item2_patterns:
        item2_matches.extend(list(re.finditer(pattern, full_text)))
    
    if item1_matches and item2_matches:
        # Find the last Item 1 that comes before the first Item 2
        item1_positions = [match.start() for match in item1_matches]
        item2_positions = [match.start() for match in item2_matches]
        
        # Sort positions to find the first Item 2
        item2_positions.sort()
        first_item2_pos = item2_positions[0] if item2_positions else len(full_text)
        
        valid_item1_positions = [pos for pos in item1_positions if pos < first_item2_pos]
        
        if valid_item1_positions:
            # Use the last valid Item 1 position before Item 2
            # This is likely the actual section, not a TOC reference
            start_pos = max(valid_item1_positions)
            end_pos = first_item2_pos
            
            section_text = full_text[start_pos:end_pos].strip()
            
            # Clean up any TOC-like elements at the beginning
            lines = section_text.splitlines()
            cleaned_lines = []
            found_content = False
            
            for line in lines:
                # Skip initial empty lines
                if not line.strip() and not found_content:
                    continue
                
                # Detect if we're still in TOC-like content at the beginning
                if not found_content:
                    if (re.match(r"^\s*ITEM\s*1\.?\s*BUSINESS\s*$", line, re.IGNORECASE) or
                        re.match(r"^\s*ITEM\s*1\.?\s*BUSINESS\s*:\s*$", line, re.IGNORECASE)):
                        # This is the header line, include it
                        cleaned_lines.append(line)
                        found_content = True
                    elif len(line.strip()) > 50:  
                        # Line is long enough to likely be content, not TOC
                        found_content = True
                        cleaned_lines.append(line)
                else:
                    cleaned_lines.append(line)
            
            if cleaned_lines:
                return "\n".join(cleaned_lines)
    
    # If all strategies fail, return None and let the original function try
    return None

def _try_extract_div_structure(soup):
    """
    Try to extract content from div-based structures like IBM's 10-K,
    which use div elements with style attributes and span tags.
    """
    # First look for the "PART I" div with text-align:center (header)
    part_i_divs = []
    for div in soup.find_all('div'):
        if hasattr(div, 'text') and re.search(r"^\s*PART\s+I\s*$", div.text.strip(), re.IGNORECASE):
            part_i_divs.append(div)
    
    if not part_i_divs:
        return None
    
    # Find a div with "Item 1. Business" (often with a colon)
    item1_divs = []
    for div in soup.find_all('div'):
        if hasattr(div, 'text') and re.search(r"^\s*Item\s+1\.?\s*Business\s*:?\s*$", div.text.strip(), re.IGNORECASE):
            item1_divs.append(div)
    
    if not item1_divs:
        return None
    
    # Find the Item 1 div that is after a Part I div
    part_i_indices = [list(soup.find_all()).index(div) for div in part_i_divs]
    item1_candidates = []
    
    for i, div in enumerate(item1_divs):
        div_index = list(soup.find_all()).index(div)
        # Find the most recent Part I before this Item 1
        previous_part_i = [idx for idx in part_i_indices if idx < div_index]
        
        if previous_part_i:
            # Score based on proximity to the Part I heading
            proximity_score = 1.0 / (div_index - max(previous_part_i))
            item1_candidates.append((div, proximity_score))
    
    if not item1_candidates:
        return None
    
    # Sort by proximity score (highest first)
    item1_candidates.sort(key=lambda x: -x[1])
    item1_div = item1_candidates[0][0]
    
    # Now collect all divs after the Item 1 div until we hit Item 2
    content_divs = []
    current = item1_div
    item2_found = False
    
    # First include the Item 1 header
    content_divs.append(current.text.strip())
    
    # Then proceed with siblings
    current = current.find_next_sibling()
    
    while current and not item2_found:
        # Check if we've reached Item 2
        if hasattr(current, 'text') and re.search(r"^\s*Item\s+2\.?\s*Properties\s*:?\s*$", 
                                                  current.text.strip(), re.IGNORECASE):
            item2_found = True
            break
        
        # Add the content if it's not empty
        if hasattr(current, 'text') and current.text.strip():
            content_divs.append(current.text.strip())
        
        current = current.find_next_sibling()
    
    if content_divs:
        result_text = "\n\n".join(content_divs)
        
        if item2_found:
            print("[INFO] Successfully extracted Item 1 content from div structure, bounded by Item 2")
        else:
            print("[WARN] Extracted Item 1 content from div structure, but didn't find Item 2 boundary")
        
        return result_text
    
    return None

marriott_description = """\
Description:
Marriott is an operator, franchisor, and licensor of hotel, residential, timeshare, and other lodging properties.
"""

marriott_business_model = """\
Business Model:
Marriott has three primary business lines with varied economic models:
- Managed hotels – Marriott operates Marriott-branded hotels that a third party owns. Marriott receives a revenue share and a profit share for all hotels it manages.
- Franchised hotels & IP – Marriott licenses their brand to allow a third-party owner to own and operate a Marriott-branded hotel. Marriott receives a revenue share from all franchises. Additionally, Marriott earns IP licensing fees for Marriott branded credit cards and residences.
- Owned / leased hotels – Marriott operates hotels they own or lease, owning the P&L of each hotel.
"""

marriott_scope = """\
Scope:
Marriott is the largest hotelier in the world:
- Countries: Operates in 138 countries.
- Rooms: Houses approximately 1.6 million rooms globally.
- Brands: Controls over 30 hotel brands.
"""

# Example 2: Spotify Business Analysis

spotify_description = """\
Description:
Spotify Technologies S.A. ("Spotify") launched in Sweden in 2008 to help artists monetize music and offer consumers a simple and legal way to access music.
"""

spotify_business_model = """\
Business Model:
The company offers two tiers of service: Premium and Ad-Supported.
- Premium Service provides a commercial-free music experience with unlimited online & offline streaming access to Spotify's catalogue. Revenue is generated through direct sales to end users and partner agreements that bundle subscriptions with additional services.
- Ad-Supported Service is free of subscription fees, offering limited on-demand access to the music catalogue and unlimited access to podcasts. Revenue comes from advertising (display, audio, and video) across the platform.
"""

spotify_scope = """\
Scope:
Spotify is registered under the laws of Luxembourg and has offices and/or operations in 184 countries and territories.
"""

def analyze_business_section(business_text):
    """
    Send the parsed business section to the gpt-4o model via the OpenAI Chat Completions API.
    The request instructs the model to return:
      - Business description
      - Business model
      - Business scope
      - Competitors within the same business segments
    """
    url = "https://api.openai.com/v1/chat/completions"
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("[ERROR] OPENAI_API_KEY is not set; cannot analyze business section.")
        return None
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    
    payload = {
        "model": "gpt-4.1",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant with expertise in analyzing SEC filings. "
                    "Your job is to extract key business insights from the provided text."
                )
            },
            {
                "role": "user",
                "content": (
                    "Analyze the following business section extracted from a 10-K filing. "
                    "Provide the following information:\n"
                    "1. Business description\n"
                    "2. Business model\n"
                    "3. Business scope\n"
                    "4. A list of the top 5 competitor's public stock tickers within the same business segments and of similar size. Return competitors in exactly this form with no added text within or after: Competitors: comp1, comp2, ... compN\n\n"
                    f"Here is an example that you might return for Marriot:\n{marriott_description},{marriott_business_model},{marriott_scope}"
                    f"Business Section Text:\n{business_text}"
                )
            }
        ],
        "max_completion_tokens": 4096,
        "temperature": 0.7
    }
    
    try:
        response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=60)
        response.raise_for_status()
        #print(response.json())
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] OpenAI API request failed: {e}")
        return None
    except ValueError as ve:
        print(f"[ERROR] Failed to parse OpenAI API response JSON: {ve}")
        return None
    
def parse_competitors(analysis_json):
    """
    Takes the JSON response from the GPT-style API and parses out 
    competitor stock tickers as a Python list.
    
    Accounts for duplicates of 'Competitors:' lines, extracting any
    comma-separated tickers it can find. For example, if the output
    includes lines like:
        **Competitors:** 
        Competitors: MGNI, TTD, DV, PERI, APPS
    this function will skip the line that lacks tickers and parse the line
    containing the actual list.
    
    Returns a deduplicated list of all parsed tickers. 
    Continues execution with print statements for any errors/warnings.
    """

    if not analysis_json:
        print("[ERROR] No analysis JSON provided.")
        return []
    
    # Attempt to locate the GPT-4-like content field
    try:
        content = extract_public_text_from_response(analysis_json, default="")
        if not content:
            raise ValueError("empty content")
    except Exception as e:
        print(f"[ERROR] Unexpected GPT-style response format: {e}")
        return []
    
    # Remove markdown asterisks from content (if present)
    content = re.sub(r"\*+", "", content)
    
    # Regex to capture lines that begin with or contain 'Competitors:'
    # and capture all text after 'Competitors:' on that line
    pattern = re.compile(r"(?i)Competitors:\s*(.+)")
    all_matches = pattern.findall(content)

    if not all_matches:
        print("[WARN] No 'Competitors:' line found in GPT output.")
        return []
    
    final_competitors = []

    # Extract any comma-separated tickers from each match
    for match in all_matches:
        possible_line = match.strip()
        # Check if there's at least one comma or recognizable ticker pattern
        # to ensure we're dealing with actual tickers and not just a heading
        if "," in possible_line or re.search(r"\b[A-Z]{1,5}\b", possible_line):
            # Example: "MGNI, TTD, DV, PERI, APPS"
            splitted = [c.strip() for c in possible_line.split(",")]
            # Remove any markdown markers from each candidate ticker
            cleaned = [re.sub(r"\*+", "", s) for s in splitted]
            cleaned = [s for s in cleaned if s]  # remove empty strings
            final_competitors.extend(cleaned)
        else:
            # This could be a heading line or empty — skip it
            print(f"[INFO] Skipping line that doesn't appear to contain tickers: '{possible_line}'")

    # Deduplicate the results
    unique_competitors = list(dict.fromkeys(final_competitors))
    
    return unique_competitors

def main():
    ticker = "GOOG"
    print(f"Fetching filings for ticker: {ticker}")
    
    filings_json = get_filings(ticker, form_type="10-K", start_date="2017-04-01", end_date="2025-04-01")
    if not filings_json:
        print("[ERROR] No filings returned. Exiting script.")
        return
    
    filing_info = get_most_recent_filing_data(filings_json)
    if not filing_info:
        print("[ERROR] Could not find most recent filing data. Exiting script.")
        return
    
    #print("Most recent filing info extracted:")
    #print(filing_info)
    
    html_data = download_10k_html(
        cik=filing_info["cik"],
        adsh_no_dashes=filing_info["adsh_no_dashes"],
        htm_filename=filing_info["htm_filename"]
    )
    if not html_data:
        print("[ERROR] Failed to download 10-K HTML. Exiting script.")
        return

    item1_text = extract_item1_text(html_data)
    
    if item1_text:
        print("\n--- PART I, ITEM 1 (BUSINESS) UNTIL ITEM 2 (PROPERTIES) ---")
        #print(item1_text)
        
        # Send the parsed business section to the gpt-4o endpoint
        print("\nSending the business section to the gpt-4o model for analysis...")
        analysis_result = analyze_business_section(item1_text)
        if analysis_result:
            print("\n--- GPT-4o Analysis Result ---")
            print(json.dumps(analysis_result, indent=2))
        else:
            print("[ERROR] GPT-4o analysis failed.")
    else:
        print("\n[WARN] Item 1 text not found.")
    
    competitors_list = parse_competitors(analysis_result)
    print("\nParsed Competitors:", competitors_list)

if __name__ == "__main__":
    main()
