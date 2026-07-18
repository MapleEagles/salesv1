from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum


class ChunkType(str, Enum):
    SECTION = "section"
    PARAGRAPH_GROUP = "paragraph_group"
    LIST = "list"
    TABLE_LIKE = "table_like"
    FALLBACK = "fallback"


class ChunkQualityStatus(str, Enum):
    GOOD = "good"
    WARNING = "warning"
    INVALID = "invalid"


@dataclass(frozen=True)
class ChunkingConfig:
    target_character_count: int = 1200
    soft_maximum_character_count: int = 1800
    hard_maximum_character_count: int = 2600
    minimum_useful_character_count: int = 150
    fallback_overlap: int = 120


@dataclass(frozen=True)
class TextUnit:
    content: str
    start_page: int
    end_page: int
    unit_type: ChunkType


@dataclass(frozen=True)
class ChunkQualityReport:
    quality_status: ChunkQualityStatus
    flags: tuple[str, ...]
    character_count: int
    token_estimate: int


@dataclass(frozen=True)
class KnowledgeChunk:
    id: str
    document_id: str
    section_id: str
    chunk_order: int
    chunk_type: ChunkType
    title: str | None
    content: str
    start_page: int
    end_page: int
    character_count: int
    token_estimate: int
    content_hash: str
    quality_status: ChunkQualityStatus
    quality_flags: tuple[str, ...]
    is_manual: bool = False


@dataclass(frozen=True)
class SectionChunkDebug:
    section_id: str
    section_title: str
    source_page_range: str
    extracted_text_length: int
    paragraph_count: int
    list_block_count: int
    table_like_block_count: int
    produced_chunk_count: int
    skipped_reason: str | None
    quality_warnings: tuple[str, ...]


@dataclass(frozen=True)
class ChunkBuildResult:
    document_id: str
    total_sections: int
    processed_sections: int
    total_chunks: int
    skipped_sections: int
    invalid_chunks: int
    warnings: tuple[str, ...]
    chunks: tuple[KnowledgeChunk, ...]
    debug: tuple[SectionChunkDebug, ...] = ()


def content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def stable_chunk_id(document_id: str, section_id: str, chunk_order: int, chunk_content_hash: str) -> str:
    payload = f"{document_id}|{section_id}|{chunk_order}|{chunk_content_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def encode_flags(flags: tuple[str, ...]) -> str:
    return json.dumps(list(flags), ensure_ascii=False)


def decode_flags(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    loaded = json.loads(value)
    return tuple(str(item) for item in loaded)
