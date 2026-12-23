"""Select structured evidence on the host before staging a forecast packet."""

from calendar import monthrange
from datetime import date, datetime

# Upper bounds in calendar years. Shorter original requests remain shorter.
YEARS = {
    "financials": 5,
    "filings": 5,
    "commentary": 3,
    "governance": 3,
    "insiders": 2,
    "market": 5,
    "peers": 5,
    "sector": 5,
    "macro": 20,
    "consensus": 2,
}


def visible(
    category: str, observed: date, available: datetime, cutoff: datetime
) -> bool:
    """Dates use the exchange calendar. Both timestamps must be timezone-aware.

    Use the actual first public availability of this specific data vintage.
    Resolve revisions after filtering. For filings, observed is publication date.
    """
    if available.utcoffset() is None or cutoff.utcoffset() is None:
        raise ValueError("timezone-aware timestamps required")
    end = cutoff.date()
    year = end.year - YEARS[category]
    start = end.replace(year=year, day=min(end.day, monthrange(year, end.month)[1]))
    return start < observed <= end and available <= cutoff
