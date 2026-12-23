import os
import requests
import json
import re
from bs4 import BeautifulSoup
from ..llm.compat import extract_public_text_from_response
from ..sec.http import sec_request_headers

def fetch_html(url):
    """
    Fetch HTML content from a URL using proper headers.
    Returns the HTML text if successful; otherwise, returns None.
    """
    headers = sec_request_headers()
    try:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()  # Raise an exception for HTTP errors
        return response.text
    except requests.RequestException as e:
        print(f"[ERROR] Failed to retrieve URL {url}. Exception: {e}")
        return None

def remove_display_none_elements(html_content):
    """
    Remove elements from the HTML that have a style attribute
    indicating 'display:none' so that hidden cells become visible
    for parsing.
    """
    try:
        soup = BeautifulSoup(html_content, "html.parser")
        # Remove all tags with a style attribute containing "display:none"
        for tag in soup.find_all(style=lambda value: value and "display:none" in value):
            tag.decompose()
        return str(soup)
    except Exception as e:
        print(f"[ERROR] Could not remove display:none elements: {e}")
        return html_content  # Return original content if something goes wrong

def parse_html_table(table):
    """
    Extracts a single HTML table as a list of lists (matrix),
    properly handling colspan and rowspan.
    """
    matrix = []
    # (row_idx, col_idx) -> {"text": cell_text, "rows_left": int}
    rowspan_tracker = {}
    rows = table.find_all("tr")

    for row_idx, row in enumerate(rows):
        # Ensure each row in the matrix is started
        if len(matrix) <= row_idx:
            matrix.append([])

        cells = row.find_all(["td", "th"])
        col_idx = 0  # we'll move through columns explicitly

        while col_idx < len(matrix[row_idx]):
            # If there's already a cell from a previous row/colspan, skip
            col_idx += 1

        for cell in cells:
            try:
                cell_text = cell.get_text(separator=" ", strip=True)
                cell_text = cell_text.replace('\xa0', ' ').strip()
            except Exception as ce:
                print(f"[WARN] Could not parse cell text in row {row_idx}: {ce}")
                cell_text = ""

            try:
                rowspan = int(cell.get("rowspan", 1))
            except:
                print("[WARN] Could not parse rowspan; defaulting to 1.")
                rowspan = 1

            try:
                colspan = int(cell.get("colspan", 1))
            except:
                print("[WARN] Could not parse colspan; defaulting to 1.")
                colspan = 1

            # Move col_idx if there's already a value in the current position (from a previous span)
            while len(matrix[row_idx]) < col_idx:
                matrix[row_idx].append("")

            # Add enough columns to accommodate this cell
            while len(matrix[row_idx]) < (col_idx + colspan):
                matrix[row_idx].append("")

            # Fill in the cell value for the current row, across all needed columns
            for c in range(colspan):
                matrix[row_idx][col_idx + c] = cell_text

            # If the cell spans multiple rows, track that
            if rowspan > 1:
                for r in range(1, rowspan):
                    spillover_row = row_idx + r
                    if len(matrix) <= spillover_row:
                        # add new rows if needed
                        while len(matrix) <= spillover_row:
                            matrix.append([])
                    # Ensure columns exist in the spillover row
                    while len(matrix[spillover_row]) < (col_idx + colspan):
                        matrix[spillover_row].append("")
                    for c in range(colspan):
                        # Only set if it’s not already filled by something else
                        if not matrix[spillover_row][col_idx + c]:
                            matrix[spillover_row][col_idx + c] = cell_text

            # Move our col index past this cell
            col_idx += colspan

    return matrix

def consolidate_table(table_matrix):
    """
    Basic approach to separate the first row as headers (if it is a header),
    and everything else as data. You can customize to handle multi‐row headers
    or other advanced logic.
    """
    if not table_matrix:
        return [], []
    # We'll treat the first row as headers
    headers = table_matrix[0]
    data = table_matrix[1:] if len(table_matrix) > 1 else []
    return headers, data

def extract_tables_as_json(html_content):
    """
    Extracts every <table> from the HTML and returns a list of JSON structures.
    Each structure has:
        {
          "table_id": str,
          "headers": [...],
          "rows": [ [row1col1, row1col2, ...], ... ]
        }
    """
    soup = BeautifulSoup(html_content, "html.parser")
    tables = soup.find_all("table")
    all_tables = []

    for idx, table in enumerate(tables, start=1):
        try:
            table_matrix = parse_html_table(table)
            headers, data = consolidate_table(table_matrix)
            all_tables.append({
                "table_id": f"Table {idx}",
                "headers": headers,
                "rows": data
            })
        except Exception as e:
            print(f"[ERROR] Failed to parse table {idx}: {e}")
            continue

    return all_tables

def write_tables_to_html(tables_json, output_filename="extracted_tables.html"):
    """
    Takes the list of tables (where each is a dict with "headers" and "rows")
    and writes them to an HTML file for visual inspection.
    """
    html_output = [
        "<html>",
        "<head><meta charset='UTF-8'><title>Extracted Tables</title></head>",
        "<body>",
        "<h1>All Extracted Tables</h1>"
    ]

    for t in tables_json:
        html_output.append(f"<h2>{t['table_id']}</h2>")
        html_output.append("<table border='1' style='border-collapse:collapse;'>")

        # Write header row (if any)
        if t["headers"]:
            html_output.append("<tr>")
            for h in t["headers"]:
                html_output.append(f"<th>{h}</th>")
            html_output.append("</tr>")

        # Write data rows
        for row in t["rows"]:
            html_output.append("<tr>")
            for cell_text in row:
                html_output.append(f"<td>{cell_text}</td>")
            html_output.append("</tr>")

        html_output.append("</table>")

    html_output.append("</body></html>")

    try:
        with open(output_filename, "w", encoding="utf-8") as f:
            f.write("\n".join(html_output))
        print(f"[INFO] Wrote {len(tables_json)} tables to {output_filename}")
    except Exception as e:
        print(f"[ERROR] Could not write to HTML file: {e}")

def analyze_financial_tables(extracted_tables):
    """
    Send the extracted tables to the 'gpt-4o' model via the OpenAI Chat Completions API.
    Instruct the model to extract key financial metrics for the past 3 years.
    Returns the JSON response if successful, else None.
    """
    url = "https://api.openai.com/v1/chat/completions"
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("[ERROR] OPENAI_API_KEY is not set; cannot analyze tables.")
        return None
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    tables_text = json.dumps(extracted_tables)

    # ----------------------------- UPDATED PROMPT -----------------------------
    prompt_instructions = (
        "You are an AI assistant with expertise in analyzing SEC filings. "
        "These tables were extracted from a 10-K filing. "
        "For each of the past 3 years, extract the following information if it exists:\n"
        "- Revenue\n"
        "- EPS (Earnings per Share)\n"
        "- Dividends\n"
        "- Stock Repurchases\n"
        "- Shares Outstanding\n"
        "- Net Income (or equivalent)\n"
        "- Operating Income (EBIT)\n"
        "- Capital Expenditures (CapEx)\n"
        "- Change in Net Working Capital\n"
        "- Effective Tax Rate\n"
        "- Total Debt\n"
        "- Shareholders' Equity\n"
        "- Interest Expense\n"
        "- Taxes (Tax Expense / Provision for Income Taxes)\n"
        "- Depreciation\n"
        "- Total Expenses\n"
        "- Marketing and Sales Expense\n"
        "- R&D Expenses\n"
        "- Cost of Revenues\n"
        "- General Administrative\n"
        "- Extraneous Expense Categories (Broken up by category)\n"
        "- Amortization (including accumulated amortization or any similarly named entries)\n"
        "- Current Assets\n"
        "- Current Liabilities\n"
        "**- Retained Earnings\n"
        "**- Cash and Cash Equivalents\n"
        "**- Total Current Assets\n"
        "**- Total Assets\n"
        "**- Total Current Liabilities\n"
        "**- Total Liabilities\n"
        "**- Net cash provided by (used in) operating activities\n"
        "**- Net cash provided by (used in) investing activities\n"
        "**- Net cash provided by (used in) financing activities\n"
        "**- Goodwill\n\n"
        "If certain information is not found, simply note it as 'NA'. Return the requested information in a standard json format. "
        "Include units of measure but convert to base units so 1 million USD becomes 1000000 USD.\n\n"
        "Tables:\n" + tables_text
    )
    # --------------------------------------------------------------------------

    payload = {
        "model": "gpt-4.1",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant with expertise in analyzing SEC filings. "
                    "Your job is to extract key financial metrics from the provided tables."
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
        response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=240)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] OpenAI API request failed: {e}")
        return None
    except ValueError as ve:
        print(f"[ERROR] Failed to parse OpenAI API response JSON: {ve}")
        return None



def parse_financial_data(analysis_json):
    """
    Takes the JSON response from an AI model and extracts
    the financial metrics from a JSON code block if present.
    If no code block is found, we do a fallback attempt:
      - search for the first valid JSON substring in the entire text.
    Returns a list of records [ {year, attribute, value, unit}, ... ].
    """
    if not analysis_json:
        print("[ERROR] No analysis JSON provided.")
        return []

    # Attempt to locate the text content
    try:
        content = extract_public_text_from_response(analysis_json, default="")
        if not content:
            raise ValueError("empty content")
    except Exception as e:
        print(f"[ERROR] Unexpected response format: {e}")
        return []

    # 1) Look for a triple-backtick JSON code fence
    pattern_codeblock = re.compile(r"```json\s*(.*?)\s*```", re.DOTALL)
    match = pattern_codeblock.search(content)

    raw_json_str = None
    if match:
        # We found a code-fenced JSON block
        raw_json_str = match.group(1).strip()
    else:
        # 2) Fallback: Try to locate any JSON object in the entire text
        #    We'll look for the first '{ ... }' substring
        print("[WARN] No JSON code block found. Attempting fallback JSON parse of entire content.")
        pattern_braces = re.compile(r"\{.*\}", re.DOTALL)
        brace_match = pattern_braces.search(content)
        if brace_match:
            raw_json_str = brace_match.group(0).strip()
        else:
            print("[ERROR] No JSON braces found in the LLM content—cannot parse.")
            return []

    # Now parse the JSON
    try:
        financial_data = json.loads(raw_json_str)
    except json.JSONDecodeError as ex:
        print(f"[ERROR] Could not parse JSON from the LLM response: {ex}")
        return []

    # Extract our normalized records
    return _extract_records_from_json(financial_data)


def _extract_records_from_json(financial_data):
    """
    Given a dict (like { "2021": {...}, "2022": {...} }),
    flatten out to a list of {year, attribute, value, unit}.
    """
    def parse_value_and_unit(text):
        if not text or text.strip().upper() == "NA":
            return None, None
        s = text.replace(",", "").strip().lower()

        # Check if it's a percentage
        if s.endswith("%"):
            numeric_part = s[:-1].strip()
            try:
                return float(numeric_part), "%"
            except ValueError:
                print(f"[WARN] Unable to parse percentage from: {text}")
                return None, None

        factor = 1.0
        unit = None

        # Expand "million" or "billion" to base amounts
        if "billion" in s:
            factor = 1e9
            s = s.replace("billion", "").strip()
        elif "million" in s:
            factor = 1e6
            s = s.replace("million", "").strip()

        # Check for "usd"
        if "usd" in s:
            unit = "USD"
            s = s.replace("usd", "").strip()

        # Attempt numeric parse
        try:
            numeric_value = float(s)
            numeric_value *= factor
            return numeric_value, unit
        except ValueError:
            print(f"[WARN] Unable to parse numeric value from: {text}")
            return None, None

    output_records = []
    # Suppose the top-level structure is { "2021": {...}, "2022": {...} }
    for year_str, entries in financial_data.items():
        if not isinstance(entries, dict):
            continue

        for attr_name, attr_val in entries.items():
            if isinstance(attr_val, str):
                val, unt = parse_value_and_unit(attr_val)
                output_records.append({
                    "year": year_str,
                    "attribute": attr_name,
                    "value": val if val is not None else "NA",
                    "unit": unt if unt else "NA"
                })
            elif isinstance(attr_val, dict):
                # If there's nesting, handle it...
                nested_value = attr_val.get("value")
                nested_unit = attr_val.get("unit")
                if nested_value is not None and nested_unit is not None:
                    combined_str = f"{nested_value} {nested_unit}"
                    val, unt = parse_value_and_unit(combined_str)
                    output_records.append({
                        "year": year_str,
                        "attribute": attr_name,
                        "value": val if val is not None else "NA",
                        "unit": unt if unt else "NA"
                    })
                else:
                    # Possibly a sub-dict of categories
                    for sub_key, sub_val in attr_val.items():
                        combined_attr = f"{attr_name} - {sub_key}"
                        if isinstance(sub_val, str):
                            val, unt = parse_value_and_unit(sub_val)
                            output_records.append({
                                "year": year_str,
                                "attribute": combined_attr,
                                "value": val if val is not None else "NA",
                                "unit": unt if unt else "NA"
                            })
                        else:
                            output_records.append({
                                "year": year_str,
                                "attribute": combined_attr,
                                "value": "NA",
                                "unit": "NA"
                            })
            else:
                # If it's not a recognized structure, store as NA
                output_records.append({
                    "year": year_str,
                    "attribute": attr_name,
                    "value": "NA",
                    "unit": "NA"
                })
    return output_records

def compute_ebitda_and_ratios(parsed_data):
    """
    Given the list of records from parse_financial_data(),
    group them by year, store *all* attributes, then compute some
    derived metrics (like EBITDA) if possible. We do NOT skip any year
    if we can't compute a particular metric.
    Returns a dict keyed by year with metrics and original attributes.
    """
    by_year = {}
    for record in parsed_data:
        yr = record["year"]
        attr = record["attribute"]
        val = record["value"]
        unit = record["unit"]
        if yr not in by_year:
            by_year[yr] = {"AllAttributes": {}}
        by_year[yr]["AllAttributes"][attr] = {
            "value": (None if val == "NA" else val),
            "unit": (None if unit == "NA" else unit)
        }

    # Example: compute EBITDA if net income, interest, taxes, depreciation, or amortization is found
    for yr, data in by_year.items():
        all_attrs = data["AllAttributes"]
        net_inc = all_attrs.get("Net Income", {}).get("value")
        interest = all_attrs.get("Interest Expense", {}).get("value")
        taxes = all_attrs.get("Taxes", {}).get("value")
        dep = all_attrs.get("Depreciation", {}).get("value")
        amort = all_attrs.get("Amortization", {}).get("value")

        ebitda_val = None
        # If net income is present, build from that
        if net_inc is not None:
            ebitda_val = net_inc
            for possible_val in [interest, taxes, dep, amort]:
                if possible_val is not None:
                    ebitda_val += possible_val

        # Store the result, even if None
        data["EBITDA"] = {
            "value": ebitda_val,
            "unit": "USD"
        }

        # You can also add more ratio calculations here
        # but do NOT skip entire years if some items are missing.

    return by_year

def print_chart_of_metrics(results_by_year):
    """
    Simple textual printout of the final metrics.
    """
    for yr in sorted(results_by_year.keys()):
        print(f"\n=== Year: {yr} ===")
        # Print all attributes
        all_attrs = results_by_year[yr]["AllAttributes"]
        for attr_name, obj in sorted(all_attrs.items()):
            v = obj["value"]
            u = obj["unit"] or ""
            if v is None:
                print(f"  {attr_name}: NA")
            else:
                print(f"  {attr_name}: {v:,.2f} {u}".strip())

        # Print computed EBITDA
        ebitda = results_by_year[yr]["EBITDA"]
        if ebitda["value"] is not None:
            print(f"  EBITDA: {ebitda['value']:,.2f} {ebitda['unit']}")
        else:
            print("  EBITDA: NA")

def main():
    # Example 10-K URL
    url = "https://www.sec.gov/Archives/edgar/data/1652044/000165204425000014/goog-20241231.htm"
    
    # 1. Fetch the raw HTML
    html_content = fetch_html(url)
    if html_content is None:
        return  # Stop if we cannot fetch HTML

    # 2. Remove display:none elements to reveal hidden table cells
    cleaned_html = remove_display_none_elements(html_content)

    # 3. Extract all tables as JSON
    extracted_tables = extract_tables_as_json(cleaned_html)

    # 4. (Optional) Write them to an HTML file to verify
    write_tables_to_html(extracted_tables, output_filename="extracted_tables.html")

    # 5. Send these tables to the LLM for analysis
    analysis_response = analyze_financial_tables(extracted_tables)
    if analysis_response is not None:
        print("[INFO] Received analysis from LLM endpoint.")
    else:
        print("[ERROR] No analysis received from LLM.")
        return

    # 6. Parse the returned JSON to a list of (year, attribute, value, unit)
    parsed_financials = parse_financial_data(analysis_response)
    if not parsed_financials:
        print("[ERROR] Could not parse any financial data from LLM response.")
        return

    # 7. Compute additional metrics (EBITDA, etc.)
    results = compute_ebitda_and_ratios(parsed_financials)

    # 8. Print them
    print_chart_of_metrics(results)

if __name__ == "__main__":
    main()
