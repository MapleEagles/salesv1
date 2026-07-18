from __future__ import annotations

import re

from src.chunking.models import ChunkType, TextUnit


LIST_RE = re.compile(r"^\s*(?:\d{1,3}[、.．]|\（\d+\）|\(\d+\)|[①②③④⑤⑥⑦⑧⑨⑩]|[-•*])\s*.+")


def segment_text_units(text: str, start_page: int, end_page: int) -> list[TextUnit]:
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]
    units: list[TextUnit] = []
    for paragraph in paragraphs:
        lines = [line for line in paragraph.splitlines() if line.strip()]
        if is_table_like(lines):
            units.append(TextUnit(paragraph, start_page, end_page, ChunkType.TABLE_LIKE))
        elif is_list_block(lines):
            units.append(TextUnit(paragraph, start_page, end_page, ChunkType.LIST))
        else:
            units.append(TextUnit(paragraph, start_page, end_page, ChunkType.PARAGRAPH_GROUP))
    return units


def is_list_block(lines: list[str]) -> bool:
    return len(lines) >= 2 and sum(1 for line in lines if LIST_RE.match(line)) >= 2


def is_table_like(lines: list[str]) -> bool:
    if len(lines) < 2:
        return False
    shaped_rows = 0
    for line in lines:
        fields = re.split(r"\s{2,}|\t|\|", line.strip())
        numeric_or_unit = bool(re.search(r"\d|%|℃|MPa|g|kg|mm|NCO/OH", line))
        if len([field for field in fields if field]) >= 3 or numeric_or_unit and len(line.split()) >= 3:
            shaped_rows += 1
    return shaped_rows >= 2
