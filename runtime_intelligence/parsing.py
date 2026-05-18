from __future__ import annotations

import re
from html import unescape


def normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", unescape(value or "")).strip()


def truncate_text(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: max(limit - 1, 0)].rstrip() + "…"


def normalize_confidence(value: object) -> float | None:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, confidence))


_PYTHON_STR_LITERAL_RE = re.compile(r"^u['\"](.+)['\"]$", re.DOTALL)


def sanitize_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = normalize_whitespace(value)
    if text:
        match = _PYTHON_STR_LITERAL_RE.match(text)
        if match:
            text = normalize_whitespace(match.group(1))
    return text or None


def sanitize_number(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        if not cleaned:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def sanitize_text_list(value: object, limit: int = 8) -> list[str]:
    if isinstance(value, str):
        text = sanitize_text(value)
        return [text] if text else []
    if not isinstance(value, list):
        return []
    output: list[str] = []
    for item in value:
        text = sanitize_text(item)
        if text and text not in output:
            output.append(text)
        if len(output) >= limit:
            break
    return output


__all__ = [
    "normalize_confidence",
    "normalize_whitespace",
    "sanitize_number",
    "sanitize_text",
    "sanitize_text_list",
    "truncate_text",
]