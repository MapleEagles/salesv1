from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from src.ingestion.pdf_parser import PDFPage
from src.structure.models import SectionCandidate, SectionSourceType, normalize_title
from src.structure.toc_detector import CHAPTER_RE, MANUAL_RE, meaningful_lines


NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+){0,2}|[一二三四五六七八九十]+、|（[一二三四五六七八九十]+）)[、.．\s]+(.+)$")
ENGLISH_TITLE_RE = re.compile(r"^[A-Z][A-Za-z0-9 /&:,-]{3,80}$")
PAGE_NUMBER_RE = re.compile(r"^(?:第\s*)?\d{1,4}(?:\s*页)?$")
PART_RE = re.compile(r"^Part\s+[IVXLC\d]+(?:\s+.+)?$", re.IGNORECASE)
FRONT_MATTER_RE = re.compile(r"^(?:前言|序言|寄语|编者按|使用说明|Introduction|Preface|.+寄语)$", re.IGNORECASE)
ARABIC_LIST_RE = re.compile(r"^\d{1,2}[、.．]\s*.+")
PAREN_LIST_RE = re.compile(r"^(?:\(\d+\)|（\d+）|①|②|③|④|⑤|⑥|⑦|⑧|⑨|⑩)\s*.+")
PROMOTIONAL_RE = re.compile(r"(扫码|公众号|微信|联系|获取资料|好友|赠)")


@dataclass(frozen=True)
class HeadingDetectionResult:
    candidates: tuple[SectionCandidate, ...]
    repeated_lines: tuple[str, ...]
    warnings: tuple[str, ...]


def detect_headings(
    pages: tuple[PDFPage, ...],
    toc_titles: set[str] | None = None,
    max_heading_length: int = 80,
) -> HeadingDetectionResult:
    repeated_lines = detect_repeated_lines(pages)
    repeated_normalized = {normalize_title(line) for line in repeated_lines}
    toc_titles = toc_titles or set()
    candidates: list[SectionCandidate] = []

    for page in pages:
        lines = meaningful_lines(page.extracted_text)
        list_like_count = sum(1 for line in lines if is_numbered_body_list_line(line))
        for index, line in enumerate(lines[:18]):
            if should_skip_line(line, repeated_normalized, max_heading_length):
                continue
            candidate = classify_heading(line, page.page_number, index, toc_titles, list_like_count)
            if candidate is not None:
                candidates.append(candidate)

    warnings = tuple(f"Suppressed repeated line: {line}" for line in repeated_lines[:20])
    return HeadingDetectionResult(candidates=tuple(candidates), repeated_lines=tuple(repeated_lines), warnings=warnings)


def detect_repeated_lines(pages: tuple[PDFPage, ...], min_ratio: float = 0.25, max_length: int = 80) -> list[str]:
    counter: Counter[str] = Counter()
    original: dict[str, str] = {}
    for page in pages:
        seen_on_page: set[str] = set()
        for line in meaningful_lines(page.extracted_text):
            if len(line) > max_length:
                continue
            normalized = normalize_title(line)
            if not normalized or normalized in seen_on_page:
                continue
            seen_on_page.add(normalized)
            counter[normalized] += 1
            original.setdefault(normalized, line)

    threshold = max(3, int(len(pages) * min_ratio))
    return [original[line] for line, count in counter.items() if count >= threshold]


def should_skip_line(line: str, repeated_normalized: set[str], max_heading_length: int) -> bool:
    normalized = normalize_title(line)
    if not normalized or normalized in repeated_normalized:
        return True
    if PAGE_NUMBER_RE.match(line.strip()):
        return True
    if len(line.strip()) > max_heading_length:
        return True
    return False


def classify_heading(
    line: str,
    page_number: int,
    order_hint: int,
    toc_titles: set[str],
    page_list_like_count: int = 0,
) -> SectionCandidate | None:
    cleaned = re.sub(r"\s+", " ", line.strip())
    normalized = normalize_title(cleaned)

    if normalized in toc_titles:
        return SectionCandidate(cleaned, 2, page_number, SectionSourceType.HEADING, 0.9, order_hint)

    if MANUAL_RE.match(cleaned):
        return SectionCandidate(cleaned, 1, page_number, SectionSourceType.HEADING, 0.94, order_hint)

    if CHAPTER_RE.match(cleaned):
        return SectionCandidate(cleaned, 1, page_number, SectionSourceType.HEADING, 0.92, order_hint)

    if PART_RE.match(cleaned):
        return SectionCandidate(cleaned, 1, page_number, SectionSourceType.HEADING, 0.88, order_hint)

    if FRONT_MATTER_RE.match(cleaned):
        return SectionCandidate(cleaned, 1, page_number, SectionSourceType.INFERRED, 0.84, order_hint)

    if is_promotional_or_contact_line(cleaned):
        return None

    numbered_match = NUMBERED_HEADING_RE.match(cleaned)
    if numbered_match:
        if is_likely_body_list_item(cleaned, page_list_like_count):
            return None
        marker = numbered_match.group(1)
        level = 3 if marker.count(".") >= 2 else 2
        confidence = 0.7 if "." in marker and not marker.endswith(".") else 0.58
        return SectionCandidate(cleaned, level, page_number, SectionSourceType.HEADING, confidence, order_hint)

    if ENGLISH_TITLE_RE.match(cleaned) and len(cleaned.split()) <= 8:
        return SectionCandidate(cleaned, 2, page_number, SectionSourceType.INFERRED, 0.6, order_hint)

    return None


def is_numbered_body_list_line(line: str) -> bool:
    cleaned = line.strip()
    return bool(ARABIC_LIST_RE.match(cleaned) or PAREN_LIST_RE.match(cleaned))


def is_promotional_or_contact_line(line: str) -> bool:
    return bool(PROMOTIONAL_RE.search(line))


def is_likely_body_list_item(line: str, page_list_like_count: int) -> bool:
    cleaned = line.strip()
    if not is_numbered_body_list_line(cleaned):
        return False
    if MANUAL_RE.match(cleaned) or CHAPTER_RE.match(cleaned):
        return False
    if PROMOTIONAL_RE.search(cleaned):
        return True
    if cleaned.endswith((":", "：", "；", ";")):
        return True
    if page_list_like_count >= 2 and not re.match(r"^\d+\.\d+", cleaned):
        return True
    if PAREN_LIST_RE.match(cleaned):
        return True
    return False
