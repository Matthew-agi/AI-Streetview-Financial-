#!/usr/bin/env python3
"""parse_form4.py – fetch **all recent Form 4 filings** for a ticker and return
all insider transactions in a tidy Python object.

This version keeps the original 8‑K‑style workflow but now iterates over **every
Form 4 hit** returned by `search‑index` (reverse‑chronological), instead of
stopping after the first one. Each filing is processed exactly as before and
collected into a list under the key `filings` so downstream code can work with
multiple results.  All existing helpers remain untouched – the only substantive
additions are:

* `_extract_form4_meta_list()` – builds a metadata list from every hit whose
  form is exactly "4".
* `get_latest_form4_trades()` – renamed internally to iterate over that list,
  gracefully continuing on errors so one bad filing doesn’t abort the entire
  run.

No other behaviour is changed; logging is still ASCII‑clean and the CLI prints
one JSON blob to stdout.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

import requests
import xml.etree.ElementTree as ET
from bs4 import BeautifulSoup
from .http import sec_request_headers

# ---------------------------------------------------------------------------
# Constants / helpers
# ---------------------------------------------------------------------------
_SEARCH = "https://efts.sec.gov/LATEST/search-index"
_BASE_ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
_COMPANY_TICKERS_JSON = "https://www.sec.gov/files/company_tickers.json"

_FORM4_START = "2022-01-01"  # Form 4 went into effect
_TODAY = datetime.utcnow().strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Logging helper – always ASCII‑clean
# ---------------------------------------------------------------------------

def _log(msg: str, lvl: str = "INFO") -> None:
    try:
        print(f"[{lvl}] {msg}")
    except UnicodeEncodeError:
        print(f"[{lvl}] {msg.encode('ascii', 'replace').decode()}")


# ---------------------------------------------------------------------------
# Step 0 – Ticker → CIK lookup (cached to ~/.cache)
# ---------------------------------------------------------------------------

def _ticker_to_cik(ticker: str) -> Optional[str]:
    cache_path = Path.home() / ".cache" / "parse_form4_company_tickers.json"
    data: dict[str, Any]

    if cache_path.exists():
        data = json.loads(cache_path.read_text())
    else:
        _log("Downloading company_tickers.json …")
        r = requests.get(_COMPANY_TICKERS_JSON, headers=sec_request_headers(), timeout=30)
        r.raise_for_status()
        data = r.json()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data))

    ticker = ticker.upper()
    for entry in data.values():  # dict keyed by 0,1,2…
        if entry["ticker"].upper() == ticker:
            return str(entry["cik_str"])
    return None


# ---------------------------------------------------------------------------
# Step 1 – Query search‑index
# ---------------------------------------------------------------------------

def _get_form4_hits(ticker: str, start: str = _FORM4_START, end: str = _TODAY) -> List[dict]:
    cik = _ticker_to_cik(ticker)
    base = (
        f"{_SEARCH}?dateRange=custom&startdt={start}&enddt={end}"
        f"&filter_forms=4&entityName={quote_plus(ticker.upper())}"
    )
    if cik:
        base += f"&ciks={cik.zfill(10)}"  # SEC expects zero‑padded 10‑digit CIK
    _log(f"Querying: {base}")
    r = requests.get(base, headers=sec_request_headers(), timeout=30)
    r.raise_for_status()
    hits = r.json().get("hits", {}).get("hits", [])
    return hits


# ---------------------------------------------------------------------------
# Step 2 – Extract metadata for **all** Form 4s
# ---------------------------------------------------------------------------

def _extract_form4_meta_list(hits: List[dict]) -> List[Dict[str, str]]:
    """Return metadata dicts for every hit whose form is exactly "4"."""
    metas: List[Dict[str, str]] = []
    for rec in hits:  # newest→oldest
        src = rec.get("_source", {})
        if src.get("form", "").strip().upper() != "4":
            continue  # skip SD, 3, 5, etc.
        try:
            cik = src.get("ciks", [""])[0].lstrip("0")
            adsh = src["adsh"]
            adsh_no_dash = adsh.replace("-", "")
            file_date = src.get("file_date", "")
            xml_fname = rec["_id"].split(":", 1)[1]
            metas.append({
                "cik": cik,
                "adsh_no_dash": adsh_no_dash,
                "xml_path": xml_fname,
                "file_date": file_date,
            })
        except Exception as exc:
            _log(f"Metadata extraction failed: {exc}", "WARN")
            continue
    return metas


# ---------------------------------------------------------------------------
# Step 3 – Download ownership.xml (unchanged)
# ---------------------------------------------------------------------------

def _download_xml(meta: Dict[str, str]) -> Optional[bytes]:
    base_folder = f"{_BASE_ARCHIVES}/{meta['cik']}/{meta['adsh_no_dash']}"
    url = f"{base_folder}/{meta['xml_path']}"
    _log(f"Downloading XML: {url}")
    try:
        r = requests.get(url, headers=sec_request_headers(), timeout=30)
        if r.ok and r.content.lstrip().startswith(b"<?xml"):
            return r.content
    except Exception as exc:
        _log(f"Primary XML fetch failed: {exc}", "WARN")

    # Fallback – crawl directory
    _log("Falling back to directory crawl …", "WARN")
    try:
        r = requests.get(base_folder + "/", headers=sec_request_headers(), timeout=30)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for a in soup.find_all("a"):
            href = a.get("href", "")
            if href.lower().endswith(".xml") and "ownership" in href.lower():
                alt_url = f"{base_folder}/{href}"
                _log(f"Trying {href} …")
                r2 = requests.get(alt_url, headers=sec_request_headers(), timeout=20)
                if r2.ok and r2.content.lstrip().startswith(b"<?xml"):
                    meta["xml_path"] = href  # update to actual file used
                    return r2.content
    except Exception as exc:
        _log(f"Directory crawl failed: {exc}", "WARN")
    return None


# ---------------------------------------------------------------------------
# Step 4 – Parse XML into Python dict (unchanged)
# ---------------------------------------------------------------------------

def _strip_ns(root: ET.Element) -> ET.Element:
    for el in root.iter():
        if "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    return root


def _safe_float(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    try:
        return float(val.replace(",", ""))
    except ValueError:
        return None


def _tx_side(code: Optional[str]) -> Optional[str]:
    return {
        "P": "Buy",  # open market or private purchase
        "S": "Sell",  # open market or private sale
        "A": "Buy",   # grant, award or other acquisition
        "D": "Sell",  # disposition to issuer, etc.
    }.get(code or "", None)


def _get_text(elem: ET.Element, path: str) -> Optional[str]:
    tgt = elem.find(path)
    if tgt is not None and tgt.text:
        return tgt.text.strip()
    return None


def _build_trade(tx: ET.Element, *, derivative: bool) -> Dict[str, Any]:
    code = _get_text(tx, ".//transactionCoding/transactionCode")
    shares = _safe_float(_get_text(tx, ".//transactionAmounts/transactionShares/value"))
    price = _safe_float(_get_text(tx, ".//transactionAmounts/transactionPricePerShare/value"))
    return {
        "derivative": derivative,
        "security_title": _get_text(tx, ".//securityTitle/value"),
        "transaction_date": _get_text(tx, ".//transactionDate/value"),
        "transaction_code": code,
        "buy_sell": _tx_side(code),
        "shares": shares,
        "price_per_share": price,
        "acquire_dispose_code": _get_text(tx, ".//transactionAmounts/transactionAcquiredDisposedCode/value"),
        "total_value": shares * price if None not in (shares, price) else None,
    }


def _parse_form4(xml_bytes: bytes) -> Dict[str, Any]:
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        # occasionally a default namespace trips things up – strip & retry once
        xml_bytes = re.sub(br"xmlns=\"[^\"]+\"", b"", xml_bytes, 1)
        root = ET.fromstring(xml_bytes)
    _strip_ns(root)

    owners: List[Dict[str, Any]] = []
    for ro in root.findall(".//reportingOwner"):
        roles: List[str] = []
        rel = ro.find(".//reportingOwnerRelationship")
        if rel is not None:
            for tag in ("isDirector", "isOfficer", "isTenPercentOwner", "isOther"):
                if rel.findtext(tag) == "1":
                    roles.append(tag[2:])
        owners.append({
            "name": _get_text(ro, ".//rptOwnerName"),
            "cik": _get_text(ro, ".//rptOwnerCik"),
            "roles": roles or None,
        })

    trades: List[Dict[str, Any]] = []
    for tx in root.findall(".//nonDerivativeTable/nonDerivativeTransaction"):
        trades.append(_build_trade(tx, derivative=False))
    for tx in root.findall(".//derivativeTable/derivativeTransaction"):
        trades.append(_build_trade(tx, derivative=True))

    return {"reportingOwners": owners, "trades": trades}


# ---------------------------------------------------------------------------
# Public API – now returns **all** Form 4 filings
# ---------------------------------------------------------------------------

def get_latest_form4_trades(ticker: str) -> Dict[str, Any]:
    """Return a dict with a `filings` list containing each filing’s parsed data
    (owners, trades, filing_metadata).  If *no* Form 4s are found an `error`
    key is returned instead.  The function name is kept for backwards
    compatibility.
    """
    try:
        hits = _get_form4_hits(ticker)
    except Exception as exc:
        return {"error": f"SEC search-index request failed: {exc}"}

    metas = _extract_form4_meta_list(hits)
    if not metas:
        return {"error": "No Form 4 filings found for ticker."}

    filings: List[Dict[str, Any]] = []
    for meta in metas:
        xml = _download_xml(meta)
        if xml is None:
            _log(f"Unable to locate ownership.xml for filing {meta['adsh_no_dash']}", "WARN")
            continue  # keep going with the next filing
        try:
            parsed = _parse_form4(xml)
            parsed["filing_metadata"] = meta
            filings.append(parsed)
        except Exception as exc:
            _log(f"Parsing failed for filing {meta['adsh_no_dash']}: {exc}", "WARN")
            continue

    return {"filings": filings}


# ---------------------------------------------------------------------------
# CLI usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        _log("Usage: python parse_form4.py <TICKER>", "ERROR")
        sys.exit(1)

    ticker = sys.argv[1].upper()
    res = get_latest_form4_trades(ticker)
    print(json.dumps(res, indent=2))
