import os
import requests
from bs4 import BeautifulSoup
import re
import json
from ..llm.compat import extract_public_text_from_response
from .tenk import (
    get_filings,
    get_most_recent_filing_data,
    download_10k_html,
)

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


def extract_pre_item1(html_text):
    """
    This function replicates the same approach used by extract_item1_text to identify
    the 'best' occurrence of Item 1. Once identified, it returns a tuple:
       (text_before_chosen_item1, chosen_item1_text)
    where 'chosen_item1_text' ends at Item 2 (as in the original approach),
    and 'text_before_chosen_item1' is everything from the beginning of the document
    up to that same identified start (NOT just the first match).
    """
    soup = BeautifulSoup(html_text, "html.parser")
    full_text = soup.get_text("\n")

    # -- Attempt the "enhanced" approach first (like _enhanced_extract_item1_text)
    enhanced_result = _enhanced_find_item1_bounds(soup)
    if enhanced_result is not None:
        # The enhanced approach found a best node for the start of Item 1
        # (start_index, end_index) in the full text. Let's slice accordingly:
        (start_idx, end_idx) = enhanced_result
        # Pre-item1 is [0 : start_idx], item1 is [start_idx : end_idx]
        pre_item1_text = full_text[:start_idx].strip()
        item1_text = full_text[start_idx:end_idx].strip()
        # Clean up extra newlines
        item1_text = re.sub(r"\n{3,}", "\n\n", item1_text)
        return pre_item1_text
    
    # -- If the enhanced approach fails, fallback to the original pattern approach
    #    (like the fallback in extract_item1_text).
    text_upper = full_text.upper()
    part1_index = text_upper.find("PART I")
    if part1_index == -1:
        part1_index = 0
    relevant_text = full_text[part1_index:]

    pattern = re.compile(r"(?is)Item\s*1\.?\s*Business(.*?)Item\s*2\.?\s*Properties")
    matches_iter = list(pattern.finditer(relevant_text))
    if not matches_iter:
        print("[WARN] No matches for 'Item 1. Business' to 'Item 2. Properties' in fallback.")
        return None

    # We replicate the logic "take the largest match" from the findall approach:
    # but now we want to track start & end indexes in relevant_text
    largest_span = None
    largest_length = -1
    for m in matches_iter:
        length = len(m.group(1))
        if length > largest_length:
            largest_length = length
            largest_span = m.span()  # (start, end) in relevant_text

    if not largest_span:
        print("[WARN] Could not identify largest Item1->Item2 span in fallback.")
        return None

    # largest_span is relative to 'relevant_text', so we must offset it by 'part1_index'
    item1_absolute_start = part1_index + largest_span[0]
    item1_absolute_end   = part1_index + largest_span[1]

    pre_item1_text = full_text[:item1_absolute_start].strip()

    return pre_item1_text


def _enhanced_find_item1_bounds(soup):
    """
    A utility that tries the same logic as _enhanced_extract_item1_text, 
    but instead of returning the text, it returns the (start_index, end_index)
    in the full text. Returns None if it fails.
    """
    # Try the div-based approach
    found_div = _try_extract_div_structure_bounds(soup)
    if found_div is not None:
        return found_div
    
    # Try the "search for potential headers" approach
    found_header_bounds = _search_for_item1_header_bounds(soup)
    if found_header_bounds is not None:
        return found_header_bounds
    
    # Fallback text approach
    found_pattern = _fallback_pattern_bounds(soup)
    return found_pattern  # can be None if not found


def _search_for_item1_header_bounds(soup):
    """
    Replicates the item1-scoring approach used in _enhanced_extract_item1_text,
    but we track the start and end positions in the overall text.
    If we succeed, returns (start_index, end_index). Otherwise None.
    """
    # Gather all content for index mapping
    full_text = soup.get_text("\n")
    all_tags = list(soup.find_all())
    potential_headers = []
    
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "p", "span", "div"]):
        if not hasattr(tag, 'text'):
            continue
        text_str = tag.text.strip()
        if re.search(r"^\s*ITEM\s*1\.?\s*BUSINESS", text_str, re.IGNORECASE) or \
           re.search(r"^\s*ITEM\s*1\.?\s*BUSINESS\s*:", text_str, re.IGNORECASE):
            potential_headers.append(tag)
    
    if not potential_headers:
        return None

    scored_headers = []
    for i, header in enumerate(potential_headers):
        score = 0
        parent = header.parent
        
        # Check for "TOC-like" patterns in the parent
        toc_patterns = [r"Item\s*\d+[A-Z]?", r"Table of Contents"]
        is_toc_like_element = any(re.search(pattern, str(parent), re.IGNORECASE) for pattern in toc_patterns)
        
        # Check siblings
        siblings = list(parent.find_all(recursive=False)) if parent else []
        nearby_siblings_texts = [sib.text for sib in siblings if hasattr(sib, 'text')]
        toc_sibling_count = sum(
            1 for stext in nearby_siblings_texts
            if any(re.search(pattern, stext, re.IGNORECASE) for pattern in toc_patterns)
        )
        
        if is_toc_like_element:
            score -= 10
        if toc_sibling_count > 1:
            score -= toc_sibling_count * 2
        
        # Style-based scoring
        if header.has_attr('style'):
            style = header['style']
            if 'bold' in style or 'font-weight' in style or 'font-weight:700' in style:
                score += 5
            if 'font-size' in style and any(size in style for size in ['12pt', '14pt', '16pt']):
                score += 3
            if 'text-align:center' in style:
                score += 2
        if header.find('b') or header.find('strong'):
            score += 5
        
        for span in header.find_all('span'):
            if span.has_attr('style'):
                st = span['style']
                if 'bold' in st or 'font-weight' in st or 'font-weight:700' in st:
                    score += 4
        
        # ID-based
        if header.has_attr('id') and any(id_text in header['id'].lower() for id_text in ['item1', 'business']):
            score += 10
        
        # Some approximate measure of real content after the heading
        sibling_text_length = 0
        sibling_count = 0
        current = header.next_sibling
        while current and sibling_count < 10:
            if hasattr(current, 'text') and current.text.strip():
                sibling_text_length += len(current.text.strip())
                sibling_count += 1
            current = current.next_sibling
        score += min(10, sibling_text_length // 100)
        
        # Position-based scoring
        if header in all_tags:
            position = all_tags.index(header) / len(all_tags)
            if 0.1 <= position <= 0.4:
                score += 5
        
        scored_headers.append((header, score, i))
    
    scored_headers.sort(key=lambda x: (-x[1], x[2]))
    best_header = scored_headers[0][0] if scored_headers else None
    if not best_header:
        return None

    # From best_header, gather text until we see "Item 2"
    full_text_upper = full_text.upper()
    
    # Find start index in full_text
    # We'll do a direct search for the text of the best_header within the full_text
    # This is approximate, but hopefully good enough for extracting a boundary.
    header_text = best_header.text.strip()
    # Because the header might appear multiple times, do a best-effort match
    header_escaped = re.escape(header_text[:50])  # limit length to avoid huge patterns
    # We'll do a naive .search on partial text
    # Just enough to find the first or best occurrence:
    possible_header_match = re.search(header_escaped, full_text, re.IGNORECASE)
    if not possible_header_match:
        # fallback: no substring match
        return None
    start_idx = possible_header_match.start()

    # Now find the next "Item 2" boundary
    item2_pattern = re.compile(r"(?i)^\s*ITEM\s*2\.?\s*PROPERTIES", re.MULTILINE)
    item2_match = item2_pattern.search(full_text, pos=start_idx)
    if not item2_match:
        # No Item 2 found - return from start_idx to end-of-file
        end_idx = len(full_text)
        print("[WARN] Extracted Item 1 content without finding Item 2 boundary (enhanced).")
    else:
        end_idx = item2_match.start()
        print("[INFO] Successfully extracted Item 1 content bounded by Item 2 (enhanced).")

    return (start_idx, end_idx)


def _try_extract_div_structure_bounds(soup):
    """
    Similar to _try_extract_div_structure but we return numeric bounds in the full text.
    """
    full_text = soup.get_text("\n")
    
    # Part I
    part_i_divs = []
    for div in soup.find_all('div'):
        if hasattr(div, 'text') and re.search(r"^\s*PART\s+I\s*$", div.text.strip(), re.IGNORECASE):
            part_i_divs.append(div)
    
    if not part_i_divs:
        return None
    
    # Item 1
    item1_divs = []
    for div in soup.find_all('div'):
        if hasattr(div, 'text') and re.search(r"^\s*Item\s+1\.?\s*Business\s*:?\s*$", div.text.strip(), re.IGNORECASE):
            item1_divs.append(div)
    
    if not item1_divs:
        return None
    
    all_tags = list(soup.find_all())
    part_i_indices = [all_tags.index(div) for div in part_i_divs if div in all_tags]
    
    item1_candidates = []
    for div in item1_divs:
        if div in all_tags:
            div_index = all_tags.index(div)
            previous_part_i = [idx for idx in part_i_indices if idx < div_index]
            if previous_part_i:
                proximity_score = 1.0 / (div_index - max(previous_part_i))
                item1_candidates.append((div, proximity_score))
    
    if not item1_candidates:
        return None
    
    item1_candidates.sort(key=lambda x: -x[1])
    item1_div = item1_candidates[0][0]
    
    # Now gather text from item1_div until we see "Item 2"
    full_text_upper = full_text.upper()
    
    # Find where item1_div text appears in the full_text
    item1_text_str = item1_div.text.strip()
    if not item1_text_str:
        return None
    
    item1_escaped = re.escape(item1_text_str[:50])  # partial match
    item1_match = re.search(item1_escaped, full_text, re.IGNORECASE)
    if not item1_match:
        return None
    start_idx = item1_match.start()
    
    # Look for "Item 2" after that
    item2_pattern = re.compile(r"(?i)^\s*Item\s+2\.?\s*Properties\s*:?\s*$", re.MULTILINE)
    item2_match = item2_pattern.search(full_text, pos=start_idx)
    if not item2_match:
        end_idx = len(full_text)
        print("[WARN] Extracted Item 1 content from div structure, but didn't find Item 2 boundary.")
    else:
        end_idx = item2_match.start()
        print("[INFO] Successfully extracted Item 1 content from div structure, bounded by Item 2.")
    
    return (start_idx, end_idx)


def _fallback_pattern_bounds(soup):
    """
    Fallback approach that looks for 'Item 1. Business' and 'Item 2. Properties'
    in the plain text. Returns (start_index, end_index) or None if not found.
    """
    full_text = soup.get_text("\n")
    item1_patterns = [
        r"(?i)ITEM\s*1\.?\s*BUSINESS",
        r"(?i)ITEM\s*1\.?\s*BUSINESS\s*:"
    ]
    item2_patterns = [
        r"(?i)ITEM\s*2\.?\s*PROPERTIES",
        r"(?i)ITEM\s*2\.?\s*PROPERTIES\s*:"
    ]
    item1_matches = []
    for p in item1_patterns:
        item1_matches.extend(list(re.finditer(p, full_text)))
    item2_matches = []
    for p in item2_patterns:
        item2_matches.extend(list(re.finditer(p, full_text)))
    
    if not item1_matches or not item2_matches:
        return None
    
    item2_positions = [m.start() for m in item2_matches]
    item2_positions.sort()
    first_item2_pos = item2_positions[0] if item2_positions else len(full_text)
    
    valid_item1_positions = [m.start() for m in item1_matches if m.start() < first_item2_pos]
    if not valid_item1_positions:
        return None
    
    # Just like the code in _enhanced_extract_item1_text fallback: 
    # "Use the last valid Item 1 position before Item 2"
    start_idx = max(valid_item1_positions)
    end_idx = first_item2_pos
    return (start_idx, end_idx)

def analyze_pre_item1_section(pre_item1_text):
    """
    Call the gpt-4o model to parse the text from the beginning of the 10-K
    to just before the *actual chosen* Item 1. We want a single piece of data:
    the number of shares outstanding, in a generalized manner.
    """
    if not pre_item1_text:
        print("[WARN] No text found before the chosen Item 1. Cannot analyze shares outstanding.")
        return None
    
    url = "https://api.openai.com/v1/chat/completions"
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("[ERROR] OPENAI_API_KEY is not set; cannot analyze shares outstanding.")
        return None
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    
    instruction_text = (
        "You are a helpful assistant with expertise in SEC filings. "
        "I have extracted all text from the start of a 10-K up to (but not including) the actual 'Item 1' section. "
        "Please find and parse the best guess at the number of shares outstanding, if stated. "
        "Return it in the format:\n\nShares Outstanding: <value>\n\n"
        "If you cannot find a definitive count, return N/A. If there are multiple classes, return the sum of all shares. Do not deviate from the requested format without additional text. Return an integer in base units."
    )
    
    payload = {
        "model": "gpt-4.1",
        "messages": [
            {
                "role": "system",
                "content": "You are a helpful assistant with expertise in SEC filings."
            },
            {
                "role": "user",
                "content": (
                    instruction_text
                    + "\n\n--- TEXT BEFORE ITEM 1 (CHOSEN) ---\n"
                    + pre_item1_text
                )
            }
        ],
        "max_completion_tokens": 2048,
        "temperature": 0.2
    }
    
    try:
        response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=60)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] OpenAI API request failed while analyzing shares outstanding: {e}")
        return None
    except ValueError as ve:
        print(f"[ERROR] Failed to parse OpenAI API response JSON for shares outstanding: {ve}")
        return None


def parse_shares_outstanding(analysis_json):
    """
    Takes the JSON response from GPT for the text prior to Item 1.
    Looks for a line in the form 'Shares Outstanding: <value>'.
    Returns the value as a string, or None if not found.
    """
    if not analysis_json:
        print("[ERROR] No analysis JSON provided for shares outstanding.")
        return None
    
    try:
        content = extract_public_text_from_response(analysis_json, default="")
        if not content:
            raise ValueError("empty content")
    except Exception as e:
        print(f"[ERROR] Unexpected GPT-style response format (shares outstanding): {e}")
        return None
    
    match = re.search(r"(?i)Shares\s+Outstanding:\s*(.*)", content)
    if match:
        return match.group(1).strip()
    
    print("[WARN] Did not find a 'Shares Outstanding:' line in GPT output.")
    return None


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
    
    print("Most recent filing info extracted:")
    print(filing_info)
    
    html_data = download_10k_html(
        cik=filing_info["cik"],
        adsh_no_dashes=filing_info["adsh_no_dashes"],
        htm_filename=filing_info["htm_filename"]
    )
    if not html_data:
        print("[ERROR] Failed to download 10-K HTML. Exiting script.")
        return

    # 1) Extract (pre_item1_text, item1_text) using the same logic that determines the best "Item 1" occurrence.
    pre_item1_text = extract_pre_item1(html_data)

    # 2) Analyze text prior to Item 1 for shares outstanding
    if pre_item1_text:
        print("\nAnalyzing pre-Item 1 text for Shares Outstanding via GPT-4o...")
        analysis_pre_item1 = analyze_pre_item1_section(pre_item1_text)
        shares_outstanding_value = parse_shares_outstanding(analysis_pre_item1)
        if shares_outstanding_value:
            print(f"[INFO] Found Shares Outstanding: {shares_outstanding_value}")
        else:
            print("[WARN] GPT-4o could not identify shares outstanding value.")
    else:
        print("\n[WARN] No text found before the chosen Item 1. Skipping shares outstanding analysis.")


if __name__ == "__main__":
    main()
