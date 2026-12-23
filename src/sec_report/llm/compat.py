import copy
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

_OSS_TOKEN_RE = re.compile(r"<\|[^>]+?\|>")
_ROLE_HEADER_RE = re.compile(
    r"^\s*(analysis|reasoning|thoughts|final(?:\s+answer|\s+response)?|answer|response)\s*:\s*(.*)$",
    re.IGNORECASE,
)

_PUBLIC_CONTENT_TYPES = {
    "",
    "text",
    "output_text",
    "input_text",
    "message_text",
    "final",
    "answer",
    "response",
}
_REASONING_CONTENT_TYPES = {
    "analysis",
    "reasoning",
    "reasoning_text",
    "reasoning_content",
    "thinking",
    "thought",
    "thoughts",
    "scratchpad",
    "summary_text",
}
_IGNORED_CONTENT_TYPES = {
    "tool_call",
    "tool_calls",
    "function_call",
    "function",
    "web_search_call",
    "file_search_call",
    "code_interpreter_call",
    "computer_call",
    "mcp_call",
}
_REASONING_FIELDS = (
    "analysis",
    "reasoning",
    "reasoning_content",
    "thought",
    "thoughts",
    "thinking",
    "scratchpad",
    "summary",
)


def _stringify_scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    return ""


def _collect_text(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (int, float, bool)):
        return [str(value)]
    if isinstance(value, list):
        out: List[str] = []
        for item in value:
            out.extend(_collect_text(item))
        return out
    if not isinstance(value, dict):
        return []

    out: List[str] = []
    consumed = set()
    preferred_keys = ("text", "output_text", "value", "summary", "content", "reasoning_content")
    for key in preferred_keys:
        if key in value:
            consumed.add(key)
            out.extend(_collect_text(value.get(key)))
    if out:
        return out

    for key, item in value.items():
        if key in consumed:
            continue
        lowered = str(key).lower()
        if lowered in {"tool_calls", "function_call", "arguments"}:
            continue
        if any(term in lowered for term in ("text", "content", "reason", "summary", "thought")):
            out.extend(_collect_text(item))
    if out:
        return out

    scalar = _stringify_scalar(value.get("message"))
    return [scalar] if scalar else []


def _join_chunks(chunks: List[str]) -> str:
    cleaned = [c.strip() for c in chunks if isinstance(c, str) and c.strip()]
    return "\n\n".join(cleaned).strip()


def _strip_control_tokens(text: str) -> str:
    if not text:
        return ""
    cleaned = text.replace("<|start|>assistant", "")
    return _OSS_TOKEN_RE.sub("", cleaned).strip()


def _extract_tag_blocks(text: str, tag: str) -> Tuple[str, ...]:
    pattern = re.compile(rf"<{tag}>(.*?)</{tag}>", re.IGNORECASE | re.DOTALL)
    return tuple(block.strip() for block in pattern.findall(text) if block.strip())


def _strip_tag_blocks(text: str, tags) -> str:
    cleaned = text
    for tag in tags:
        pattern = re.compile(rf"<{tag}>(.*?)</{tag}>", re.IGNORECASE | re.DOTALL)
        cleaned = pattern.sub("", cleaned)
    return cleaned


def _split_oss_channels(text: str) -> Tuple[str, str]:
    if "<|channel|>" not in text:
        return "", ""
    pattern = re.compile(r"<\|channel\|>(analysis|final)<\|message\|>")
    segments = []
    current_type = None
    last_idx = 0
    for match in pattern.finditer(text):
        if current_type is not None:
            segments.append((current_type, text[last_idx:match.start()]))
        current_type = match.group(1)
        last_idx = match.end()
    if current_type is not None:
        segments.append((current_type, text[last_idx:]))

    finals = [_strip_control_tokens(seg) for kind, seg in segments if kind == "final"]
    analyses = [_strip_control_tokens(seg) for kind, seg in segments if kind == "analysis"]
    public = next((s for s in reversed(finals) if s), "")
    thoughts = "\n\n".join(s for s in analyses if s)
    return public, thoughts


def _split_json_payload(text: str) -> Tuple[str, str]:
    candidate = text.strip()
    payload = None
    if candidate.startswith("{") and candidate.endswith("}"):
        try:
            payload = json.loads(candidate)
        except Exception:
            payload = None
    if payload is None:
        fenced = re.findall(
            r"```(?:json)?\s*(\{.*?\})\s*```",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        for block in fenced:
            try:
                payload = json.loads(block)
                break
            except Exception:
                payload = None
    if not isinstance(payload, dict):
        return "", ""

    def _get_first_key(dct: dict, keys) -> str:
        for key in keys:
            val = dct.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return ""

    public = _get_first_key(payload, ["final", "answer", "response", "content", "output"])
    thoughts = _get_first_key(
        payload,
        ["analysis", "reasoning", "reasoning_content", "thoughts", "scratchpad"],
    )
    if public or thoughts:
        return _strip_control_tokens(public), _strip_control_tokens(thoughts)
    return "", ""


def _split_xml_tags(text: str) -> Tuple[str, str]:
    final_blocks = list(_extract_tag_blocks(text, "final"))
    analysis_blocks = (
        list(_extract_tag_blocks(text, "think"))
        + list(_extract_tag_blocks(text, "thinking"))
        + list(_extract_tag_blocks(text, "analysis"))
        + list(_extract_tag_blocks(text, "reasoning"))
    )

    if not final_blocks and not analysis_blocks:
        return "", ""

    public = ""
    if final_blocks:
        public = _strip_control_tokens(final_blocks[-1])
    else:
        cleaned = _strip_tag_blocks(text, ["think", "thinking", "analysis", "reasoning"])
        public = _strip_control_tokens(cleaned)

    thoughts = "\n\n".join(_strip_control_tokens(b) for b in analysis_blocks if b)
    return public.strip(), thoughts.strip()


def _split_role_headers(text: str) -> Tuple[str, str]:
    raw_lines = text.splitlines()
    lines = []
    for line in raw_lines:
        if _ROLE_HEADER_RE.match(line):
            split_match = re.search(r"\s+(final|answer|response)\s*:", line, re.IGNORECASE)
            if split_match:
                lines.append(line[:split_match.start()].rstrip())
                lines.append(line[split_match.start():].lstrip())
                continue
        lines.append(line)
    sections = {
        "analysis": [],
        "reasoning": [],
        "thoughts": [],
        "final": [],
        "answer": [],
        "response": [],
    }
    current = None
    found = False
    for line in lines:
        match = _ROLE_HEADER_RE.match(line)
        if match:
            found = True
            label = match.group(1).lower()
            if label.startswith("final"):
                label = "final"
            content = match.group(2).strip()
            current = label
            if content:
                sections[label].append(content)
            continue
        if current:
            sections[current].append(line)

    if not found:
        return "", ""

    public = "\n".join(sections["final"] + sections["answer"] + sections["response"]).strip()
    thoughts = "\n".join(sections["analysis"] + sections["reasoning"] + sections["thoughts"]).strip()
    return _strip_control_tokens(public), _strip_control_tokens(thoughts)


def split_thinking_text(text: str, marker: str = "</think>") -> Tuple[str, str]:
    if not text:
        return "", ""
    oss_public, oss_thoughts = _split_oss_channels(text)
    if oss_public or oss_thoughts:
        return oss_public or "", oss_thoughts or ""
    json_public, json_thoughts = _split_json_payload(text)
    if json_public or json_thoughts:
        return json_public or "", json_thoughts or ""
    xml_public, xml_thoughts = _split_xml_tags(text)
    if xml_public or xml_thoughts:
        return xml_public or "", xml_thoughts or ""
    role_public, role_thoughts = _split_role_headers(text)
    if role_public or role_thoughts:
        return role_public or "", role_thoughts or ""

    markers = [marker, "</thinking>", "</analysis>", "</reasoning>"]
    for split_marker in markers:
        parts = text.split(split_marker, 1)
        if len(parts) == 2:
            return _strip_control_tokens(parts[1]), _strip_control_tokens(parts[0])

    return _strip_control_tokens(text), ""


def _collect_from_content(value: Any, public_chunks: List[str], thought_chunks: List[str]) -> None:
    if value is None:
        return
    if isinstance(value, str):
        public_chunks.append(value)
        return
    if isinstance(value, list):
        for part in value:
            _collect_from_content(part, public_chunks, thought_chunks)
        return
    if not isinstance(value, dict):
        scalar = _stringify_scalar(value)
        if scalar:
            public_chunks.append(scalar)
        return

    item_type = str(value.get("type", "")).lower()
    if item_type in _IGNORED_CONTENT_TYPES:
        return
    if item_type in _REASONING_CONTENT_TYPES:
        thought_chunks.extend(_collect_text(value))
        return
    if item_type in _PUBLIC_CONTENT_TYPES:
        public_chunks.extend(_collect_text(value))
        return

    if item_type == "message":
        _collect_from_content(value.get("content"), public_chunks, thought_chunks)
        return
    if item_type == "reasoning":
        thought_chunks.extend(_collect_text(value))
        return

    has_reasoning_key = any(key in value for key in _REASONING_FIELDS)
    if has_reasoning_key:
        for key in _REASONING_FIELDS:
            thought_chunks.extend(_collect_text(value.get(key)))
    else:
        public_chunks.extend(_collect_text(value))


def _collect_from_message(message: Any, public_chunks: List[str], thought_chunks: List[str]) -> None:
    if message is None:
        return
    if not isinstance(message, dict):
        _collect_from_content(message, public_chunks, thought_chunks)
        return

    for key in _REASONING_FIELDS:
        thought_chunks.extend(_collect_text(message.get(key)))
    _collect_from_content(message.get("content"), public_chunks, thought_chunks)

    if not public_chunks:
        refusal = message.get("refusal")
        if isinstance(refusal, str) and refusal.strip():
            public_chunks.append(refusal.strip())


def _collect_from_output_item(item: Any, public_chunks: List[str], thought_chunks: List[str]) -> None:
    if item is None:
        return
    if not isinstance(item, dict):
        _collect_from_content(item, public_chunks, thought_chunks)
        return

    item_type = str(item.get("type", "")).lower()
    if item_type in _IGNORED_CONTENT_TYPES:
        return
    if item_type == "message":
        _collect_from_content(item.get("content"), public_chunks, thought_chunks)
        return
    if item_type == "reasoning":
        thought_chunks.extend(_collect_text(item))
        return

    if item_type in _REASONING_CONTENT_TYPES:
        thought_chunks.extend(_collect_text(item))
    else:
        _collect_from_content(item.get("content"), public_chunks, thought_chunks)
        public_chunks.extend(_collect_text(item.get("output_text")))


def extract_text_and_thoughts_from_response(resp: Any) -> Tuple[str, str]:
    if resp is None:
        return "", ""
    if isinstance(resp, str):
        return split_thinking_text(resp)
    if not isinstance(resp, dict):
        text = _stringify_scalar(resp)
        return split_thinking_text(text)

    public_chunks: List[str] = []
    thought_chunks: List[str] = []

    choices = resp.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            _collect_from_message(choice.get("message"), public_chunks, thought_chunks)
            _collect_from_content(choice.get("content"), public_chunks, thought_chunks)
            thought_chunks.extend(_collect_text(choice.get("reasoning")))
            thought_chunks.extend(_collect_text(choice.get("reasoning_content")))

    output = resp.get("output")
    if isinstance(output, list):
        for item in output:
            _collect_from_output_item(item, public_chunks, thought_chunks)

    _collect_from_content(resp.get("content"), public_chunks, thought_chunks)
    public_chunks.extend(_collect_text(resp.get("output_text")))
    public_chunks.extend(_collect_text(resp.get("text")))
    for key in _REASONING_FIELDS:
        thought_chunks.extend(_collect_text(resp.get(key)))

    public = _join_chunks(public_chunks)
    thoughts = _join_chunks(thought_chunks)

    if public:
        split_public, split_thoughts = split_thinking_text(public)
        public = split_public
        thoughts = _join_chunks([thoughts, split_thoughts])

    return public.strip(), thoughts.strip()


def extract_public_text_from_response(resp: Any, default: str = "") -> str:
    public, _ = extract_text_and_thoughts_from_response(resp)
    return public if public else default


def _endpoint_host(base_url: str) -> str:
    if not base_url:
        return ""
    parsed = urlparse(base_url if "://" in base_url else f"https://{base_url}")
    return (parsed.netloc or "").lower()


def _is_openai_endpoint(base_url: str) -> bool:
    host = _endpoint_host(base_url)
    return host.endswith("openai.com") or "openai.azure.com" in host


def _is_deepseek_reasoning_model(model: str) -> bool:
    m = (model or "").strip().lower()
    if not m:
        return False
    return "deepseek-reasoner" in m or ("deepseek" in m and ("/r1" in m or "-r1" in m))


def _apply_reasoning_controls(
    payload: Dict[str, Any],
    *,
    model: str,
) -> None:
    reasoning_effort = (
        os.getenv("LLM_REASONING_EFFORT")
        or os.getenv("OPENAI_REASONING_EFFORT")
        or ""
    ).strip().lower()
    if reasoning_effort and "reasoning_effort" not in payload:
        payload["reasoning_effort"] = reasoning_effort

    thinking_mode = (os.getenv("LLM_THINKING_MODE") or "").strip().lower()
    if not thinking_mode:
        return
    if _is_deepseek_reasoning_model(model):
        if thinking_mode in {"off", "disable", "disabled", "false", "0"}:
            payload["thinking"] = {"type": "disabled"}
        elif thinking_mode in {"on", "enable", "enabled", "true", "1"}:
            payload["thinking"] = {"type": "enabled"}


def normalize_chat_payload(
    payload: Dict[str, Any],
    *,
    base_url: str = "",
    model: str = "",
) -> Dict[str, Any]:
    normalized = copy.deepcopy(payload)
    resolved_model = model or str(normalized.get("model", ""))

    use_max_completion_tokens = _is_openai_endpoint(base_url)
    if use_max_completion_tokens:
        if "max_tokens" in normalized and "max_completion_tokens" not in normalized:
            normalized["max_completion_tokens"] = normalized.pop("max_tokens")
    else:
        if "max_completion_tokens" in normalized and "max_tokens" not in normalized:
            normalized["max_tokens"] = normalized.pop("max_completion_tokens")

    if _is_deepseek_reasoning_model(resolved_model):
        for key in ("temperature", "top_p", "presence_penalty", "frequency_penalty"):
            normalized.pop(key, None)

    _apply_reasoning_controls(normalized, model=resolved_model)

    return normalized


def _swap_token_param(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    alt = copy.deepcopy(payload)
    if "max_tokens" in alt and "max_completion_tokens" not in alt:
        alt["max_completion_tokens"] = alt.pop("max_tokens")
        return alt
    if "max_completion_tokens" in alt and "max_tokens" not in alt:
        alt["max_tokens"] = alt.pop("max_completion_tokens")
        return alt
    return None


def _remove_sampling_params(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if "temperature" not in payload and "top_p" not in payload:
        return None
    alt = copy.deepcopy(payload)
    alt.pop("temperature", None)
    alt.pop("top_p", None)
    return alt


def _remove_reasoning_controls(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if "reasoning_effort" not in payload and "thinking" not in payload:
        return None
    alt = copy.deepcopy(payload)
    alt.pop("reasoning_effort", None)
    alt.pop("thinking", None)
    return alt


def _error_text(response: requests.Response) -> str:
    try:
        body = response.json()
    except Exception:
        return response.text.lower()
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            message = err.get("message")
            if isinstance(message, str):
                return message.lower()
        if isinstance(err, str):
            return err.lower()
        message = body.get("message")
        if isinstance(message, str):
            return message.lower()
    return response.text.lower()


def _is_retryable_payload_error(error_text: str) -> bool:
    if not error_text:
        return False
    markers = (
        "unknown parameter",
        "unsupported parameter",
        "unrecognized request argument",
        "invalid request",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "reasoning",
    )
    return any(marker in error_text for marker in markers)


def post_chat_completion(
    base_url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    *,
    timeout: int = 120,
    session: Optional[requests.Session] = None,
) -> requests.Response:
    client = session if session is not None else requests
    normalized = normalize_chat_payload(
        payload,
        base_url=base_url,
        model=str(payload.get("model", "")),
    )

    variants: List[Dict[str, Any]] = [normalized]
    swapped = _swap_token_param(normalized)
    if swapped is not None:
        variants.append(swapped)
    stripped = _remove_sampling_params(normalized)
    if stripped is not None:
        variants.append(stripped)
        swapped_stripped = _swap_token_param(stripped)
        if swapped_stripped is not None:
            variants.append(swapped_stripped)
    no_reasoning_controls = _remove_reasoning_controls(normalized)
    if no_reasoning_controls is not None:
        variants.append(no_reasoning_controls)
        swapped_no_reasoning = _swap_token_param(no_reasoning_controls)
        if swapped_no_reasoning is not None:
            variants.append(swapped_no_reasoning)

    unique_variants: List[Dict[str, Any]] = []
    seen = set()
    for variant in variants:
        key = json.dumps(variant, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        unique_variants.append(variant)

    last_response: Optional[requests.Response] = None
    for index, variant in enumerate(unique_variants):
        response = client.post(base_url, headers=headers, json=variant, timeout=timeout)
        if response.status_code != 400:
            return response

        last_response = response
        if index == len(unique_variants) - 1:
            return response
        error_text = _error_text(response)
        if not _is_retryable_payload_error(error_text):
            return response

    return last_response if last_response is not None else client.post(
        base_url,
        headers=headers,
        json=normalized,
        timeout=timeout,
    )
