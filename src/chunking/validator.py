from __future__ import annotations

import re

from src.chunking.models import ChunkingConfig, ChunkQualityReport, ChunkQualityStatus


def estimate_tokens(text: str) -> int:
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except (ImportError, ValueError, RuntimeError):
        chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
        other_chars = max(0, len(text) - chinese_chars)
        return max(1, chinese_chars + other_chars // 4)


def validate_chunk(
    content: str,
    start_page: int,
    end_page: int,
    config: ChunkingConfig,
    forced_split: bool = False,
    duplicate: bool = False,
) -> ChunkQualityReport:
    flags: list[str] = []
    character_count = len(content)
    token_estimate = estimate_tokens(content)

    if not content.strip():
        flags.append("empty_content")
    if start_page < 1 or end_page < start_page:
        flags.append("invalid_page_range")
    if character_count < config.minimum_useful_character_count:
        flags.append("too_short")
    if character_count > config.hard_maximum_character_count:
        flags.append("too_long")
    if forced_split:
        flags.append("forced_split")
    if duplicate:
        flags.append("duplicate_content")
    if re.search(r" {4,}", content):
        flags.append("suspicious_whitespace")

    serious = {"empty_content", "invalid_page_range", "too_long"}
    if any(flag in serious for flag in flags):
        status = ChunkQualityStatus.INVALID
    elif flags:
        status = ChunkQualityStatus.WARNING
    else:
        status = ChunkQualityStatus.GOOD

    return ChunkQualityReport(status, tuple(flags), character_count, token_estimate)
