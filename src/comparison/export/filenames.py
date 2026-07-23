from __future__ import annotations

import re
from datetime import datetime


WINDOWS_FORBIDDEN = r'<>:"/\|?*'


def safe_export_filename(products: tuple[str, ...], extension: str, generated_at: str, max_length: int = 140) -> str:
    timestamp = _timestamp(generated_at)
    product_part = "_vs_".join(_slug(product) for product in products[:4]) or "comparison"
    stem = collapse_separators(f"product-comparison_{product_part}_{timestamp}")
    filename = f"{stem}.{extension.lstrip('.')}"
    if len(filename) <= max_length:
        return filename
    suffix = f"_{timestamp}.{extension.lstrip('.')}"
    allowed_stem = max(max_length - len(suffix), 20)
    return f"{stem[:allowed_stem].rstrip('_-.')}{suffix}"


def collapse_separators(value: str) -> str:
    return re.sub(r"[-_]{2,}", "_", value).strip("._-")


def _slug(value: str) -> str:
    cleaned = "".join("_" if character in WINDOWS_FORBIDDEN or character.isspace() else character for character in value.strip())
    cleaned = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", cleaned, flags=re.UNICODE)
    return collapse_separators(cleaned) or "product"


def _timestamp(value: str) -> str:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).strftime("%Y%m%d-%H%M%S")
    except ValueError:
        return re.sub(r"\D", "", value)[:14] or "00000000-000000"
