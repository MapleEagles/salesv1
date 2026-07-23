from __future__ import annotations

import re
from datetime import datetime

from src.comparison.export.filenames import collapse_separators
from src.customers.export.sanitization import sanitize_export_text


WINDOWS_FORBIDDEN = r'<>:"/\|?*'


def safe_project_report_filename(
    customer_name: str,
    project_title: str,
    extension: str,
    generated_at: str,
    action_items_only: bool = False,
    max_length: int = 150,
) -> str:
    prefix = "customer-project-actions" if action_items_only else "customer-project"
    timestamp = _timestamp(generated_at)
    stem = collapse_separators(f"{prefix}_{_slug(customer_name)}_{_slug(project_title)}_{timestamp}")
    extension = extension.lstrip(".")
    filename = f"{stem}.{extension}"
    if len(filename) <= max_length:
        return filename
    suffix = f"_{timestamp}.{extension}"
    allowed_stem = max(max_length - len(suffix), 24)
    return f"{stem[:allowed_stem].rstrip('_-.')}{suffix}"


def _slug(value: str) -> str:
    cleaned = sanitize_export_text(value)
    cleaned = re.sub(r"\b[\w.+-]+@[\w.-]+\.\w+\b", "", cleaned)
    cleaned = re.sub(r"\+?\d[\d\s().-]{7,}\d", "", cleaned)
    cleaned = "".join("_" if character in WINDOWS_FORBIDDEN or character.isspace() else character for character in cleaned.strip())
    cleaned = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", cleaned, flags=re.UNICODE)
    return collapse_separators(cleaned) or "project"


def _timestamp(value: str) -> str:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).strftime("%Y%m%d-%H%M%S")
    except ValueError:
        return re.sub(r"\D", "", value)[:14] or "00000000-000000"
