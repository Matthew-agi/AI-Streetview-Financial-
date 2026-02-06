import os
from typing import Dict, Optional

DEFAULT_SEC_USER_AGENT = "sec-reporting/1.0 (contact: your_email@example.com)"
_warned_missing_user_agent = False


def _resolve_sec_user_agent() -> str:
    value = (os.getenv("SEC_USER_AGENT") or "").strip()
    if value:
        return value
    global _warned_missing_user_agent
    if not _warned_missing_user_agent:
        print(
            "[WARNING] SEC_USER_AGENT is not set; using default placeholder user-agent. "
            "Set SEC_USER_AGENT in .env before production runs."
        )
        _warned_missing_user_agent = True
    return DEFAULT_SEC_USER_AGENT


def sec_request_headers(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    headers = {"User-Agent": _resolve_sec_user_agent()}
    if extra:
        headers.update(extra)
    return headers
