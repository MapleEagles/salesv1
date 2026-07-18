from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from enum import Enum


class SectionSourceType(str, Enum):
    TOC = "toc"
    HEADING = "heading"
    MANUAL = "manual"
    INFERRED = "inferred"


class StructureStatus(str, Enum):
    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    EMPTY = "EMPTY"


@dataclass(frozen=True)
class SectionCandidate:
    title: str
    level: int
    page_number: int
    source_type: SectionSourceType
    confidence: float
    order_hint: int = 0
    referenced_page: int | None = None


@dataclass(frozen=True)
class CandidateDiagnostic:
    title: str
    page_number: int
    proposed_level: int
    source_type: SectionSourceType
    confidence: float
    accepted: bool
    reason: str


@dataclass(frozen=True)
class DocumentSection:
    id: str
    document_id: str
    parent_section_id: str | None
    title: str
    normalized_title: str
    level: int
    order_index: int
    start_page: int
    end_page: int
    source_type: SectionSourceType
    confidence: float | None
    is_manual: bool = False


@dataclass(frozen=True)
class DocumentStructure:
    document_id: str
    sections: tuple[DocumentSection, ...]
    detected_toc_pages: tuple[int, ...]
    warnings: tuple[str, ...]
    status: StructureStatus
    diagnostics: tuple[CandidateDiagnostic, ...] = ()


def normalize_title(title: str) -> str:
    normalized = re.sub(r"\s+", " ", title).strip()
    normalized = normalized.strip(".。·•…-—_ ")
    return normalized.casefold()


def stable_section_id(document_id: str, level: int, title: str, start_page: int) -> str:
    payload = f"{document_id}|{level}|{normalize_title(title)}|{start_page}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def with_page_range(section: DocumentSection, end_page: int) -> DocumentSection:
    return replace(section, end_page=max(section.start_page, end_page))
