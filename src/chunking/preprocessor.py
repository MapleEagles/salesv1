from __future__ import annotations

import re
from collections import Counter

from src.ingestion.pdf_parser import PDFPage
from src.structure.models import DocumentSection, normalize_title


PAGE_NUMBER_RE = re.compile(r"^(?:第\s*)?\d{1,4}(?:\s*页)?$")


def detect_repeated_lines(pages: tuple[PDFPage, ...], min_ratio: float = 0.25, max_length: int = 80) -> set[str]:
    counter: Counter[str] = Counter()
    for page in pages:
        seen: set[str] = set()
        for line in page.extracted_text.splitlines():
            cleaned = normalize_line(line)
            if not cleaned or len(cleaned) > max_length or PAGE_NUMBER_RE.match(cleaned):
                continue
            normalized = normalize_title(cleaned)
            if normalized in seen:
                continue
            seen.add(normalized)
            counter[normalized] += 1
    threshold = max(3, int(len(pages) * min_ratio))
    return {line for line, count in counter.items() if count >= threshold}


def section_text_from_pages(
    pages: tuple[PDFPage, ...],
    section: DocumentSection,
    repeated_lines: set[str] | None = None,
) -> str:
    repeated_lines = repeated_lines or set()
    parts: list[str] = []
    for page in pages:
        if section.start_page <= page.page_number <= section.end_page:
            parts.append(preprocess_page_text(page.extracted_text, repeated_lines))
    return "\n\n".join(part for part in parts if part).strip()


def preprocess_page_text(text: str, repeated_lines: set[str]) -> str:
    lines: list[str] = []
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        cleaned = normalize_line(raw_line)
        if not cleaned:
            lines.append("")
            continue
        if normalize_title(cleaned) in repeated_lines or PAGE_NUMBER_RE.match(cleaned):
            continue
        lines.append(cleaned)
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def normalize_line(line: str) -> str:
    return re.sub(r"[ \t\f\v]+", " ", line).strip()
