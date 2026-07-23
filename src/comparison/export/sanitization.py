from __future__ import annotations

import re


def sanitize_text(value: object, limit: int | None = None) -> str:
    cleaned = re.sub(r"[A-Za-z]:[\\/][^\s]+", "[local path removed]", str(value))
    cleaned = re.sub(r"\s+\n", "\n", cleaned).strip()
    if limit is not None and len(cleaned) > limit:
        return f"{cleaned[: max(limit - 22, 0)].rstrip()} [excerpt truncated]"
    return cleaned
