from __future__ import annotations

import re

from src.comparison.export.sanitization import sanitize_text as base_sanitize_text


API_KEY_PATTERN = re.compile(r"\b(?:sk|sess|proj)-[A-Za-z0-9_-]{12,}\b")
WINDOWS_PATH_PATTERN = re.compile(r"\b[A-Za-z]:[\\/][^\s,;)\]}]+")
POSIX_PATH_PATTERN = re.compile(r"(?<![\w:])/(?:Users|home|var|tmp|mnt|opt|data|chroma|database)(?:/[^\s,;)\]}]+)+")
TRACEBACK_PATTERN = re.compile(r"(?is)Traceback \(most recent call last\):.*?(?=\n\S|\Z)")
SECRET_LINE_PATTERN = re.compile(r"(?im)^\s*(?:OPENAI_[A-Z_]*|API[_-]?KEY|SECRET|TOKEN)\s*=.*$")
PROMPT_PAYLOAD_PATTERN = re.compile(r"(?is)\b(?:system_prompt|developer_prompt|hidden_prompt|raw_request|messages_json)\b\s*[:=]\s*.+?(?=\n\S|\Z)")


def sanitize_export_text(value: object, limit: int | None = None) -> str:
    cleaned = base_sanitize_text(value)
    cleaned = WINDOWS_PATH_PATTERN.sub("[local path removed]", cleaned)
    cleaned = POSIX_PATH_PATTERN.sub("[local path removed]", cleaned)
    cleaned = API_KEY_PATTERN.sub("[secret removed]", cleaned)
    cleaned = TRACEBACK_PATTERN.sub("[traceback removed]", cleaned)
    cleaned = SECRET_LINE_PATTERN.sub("[secret removed]", cleaned)
    cleaned = PROMPT_PAYLOAD_PATTERN.sub("[internal prompt removed]", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if limit is not None and len(cleaned) > limit:
        return f"{cleaned[: max(limit - 22, 0)].rstrip()} [excerpt truncated]"
    return cleaned


def not_provided(value: object, fallback: str = "Not provided") -> str:
    cleaned = sanitize_export_text(value)
    return cleaned if cleaned else fallback
