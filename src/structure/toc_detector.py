from __future__ import annotations

import re
from dataclasses import dataclass

from src.ingestion.pdf_parser import PDFPage
from src.structure.models import SectionCandidate, SectionSourceType, normalize_title


TOC_MARKER_RE = re.compile(r"(目录|目\s*录|contents|table\s+of\s+contents)", re.IGNORECASE)
DOT_LEADER_RE = re.compile(r"^(?P<title>.+?)(?:\.{2,}|…{2,}|·{2,}|\s{2,})\s*(?P<page>\d{1,4})$")
AMBIGUOUS_DOT_RE = re.compile(r"^.+?(?:\.{2,}|…{2,}|·{2,})\s*\S+$")
NUMBERED_TOC_RE = re.compile(r"^(?P<number>(?:\d+\.)+\d*|\d+\.|第[一二三四五六七八九十百\d]+[章节]|Chapter\s+\d+|手册\s*\d+)[、.\s-]*(?P<title>.+?)(?:\s+|\.{2,}|…{2,})(?P<page>\d{1,4})$", re.IGNORECASE)
MANUAL_RE = re.compile(r"^手册\s*(?P<number>\d+)[、.．\s]*(?P<title>.+)$")
CHAPTER_RE = re.compile(r"^(第[一二三四五六七八九十百\d]+[章节]|Chapter\s+\d+)[、.．\s]*(?P<title>.*)$", re.IGNORECASE)


@dataclass(frozen=True)
class TOCDetectionResult:
    candidates: tuple[SectionCandidate, ...]
    detected_toc_pages: tuple[int, ...]
    warnings: tuple[str, ...]


def detect_toc_entries(pages: tuple[PDFPage, ...]) -> TOCDetectionResult:
    candidates: list[SectionCandidate] = []
    detected_pages: list[int] = []
    warnings: list[str] = []

    for page in pages:
        lines = meaningful_lines(page.extracted_text)
        parsed_lines = [parse_toc_line(line, page.page_number, index) for index, line in enumerate(lines)]
        page_candidates = [candidate for candidate in parsed_lines if candidate is not None]
        marker_found = bool(TOC_MARKER_RE.search(page.extracted_text))

        if marker_found or len(page_candidates) >= 3:
            detected_pages.append(page.page_number)
            candidates.extend(page_candidates)
            ambiguous = sum(1 for line in lines if looks_like_toc_line(line) and parse_toc_line(line, page.page_number, 0) is None)
            if ambiguous:
                warnings.append(f"Page {page.page_number} has {ambiguous} ambiguous TOC-like lines.")

    return TOCDetectionResult(
        candidates=tuple(candidates),
        detected_toc_pages=tuple(sorted(set(detected_pages))),
        warnings=tuple(warnings),
    )


def meaningful_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def looks_like_toc_line(line: str) -> bool:
    return bool(DOT_LEADER_RE.search(line) or NUMBERED_TOC_RE.search(line) or AMBIGUOUS_DOT_RE.search(line))


def parse_toc_line(line: str, physical_page: int, order_hint: int) -> SectionCandidate | None:
    cleaned = re.sub(r"\s+", " ", line.strip())
    match = NUMBERED_TOC_RE.match(cleaned) or DOT_LEADER_RE.match(cleaned)
    if not match:
        return None

    title = extract_toc_title(cleaned, match.group("page"))
    referenced_page = int(match.group("page"))
    if not title or normalize_title(title).isdigit():
        return None

    level = infer_level_from_title(title)
    confidence = 0.88 if referenced_page > 0 else 0.7
    return SectionCandidate(
        title=title,
        level=level,
        page_number=max(1, referenced_page),
        source_type=SectionSourceType.TOC,
        confidence=confidence,
        order_hint=order_hint,
        referenced_page=referenced_page,
    )


def infer_level_from_title(title: str) -> int:
    if MANUAL_RE.match(title) or CHAPTER_RE.match(title):
        return 1
    if re.match(r"^\d+\.\d+\.\d+", title):
        return 3
    if re.match(r"^\d+\.\d+", title) or re.match(r"^（[一二三四五六七八九十]+）", title):
        return 2
    if re.match(r"^\d+\.|^[一二三四五六七八九十]+、", title):
        return 2
    return 2


def strip_trailing_page_number(title: str) -> str:
    return re.sub(r"\s+\d{1,4}$", "", title).strip()


def extract_toc_title(line: str, page_text: str) -> str:
    title = re.sub(rf"\s*{re.escape(page_text)}$", "", line).strip()
    title = re.sub(r"(?:\.{2,}|…{2,}|·{2,})$", "", title).strip()
    return strip_trailing_page_number(title)
