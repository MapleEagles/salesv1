from __future__ import annotations

import re

from src.retrieval.models import RetrievalQuery, RetrievedChunk


def normalize_text_for_deduplication(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def passes_filters(chunk: RetrievedChunk, query: RetrievalQuery) -> bool:
    if query.document_ids and chunk.document_id not in query.document_ids:
        return False
    if query.section_ids and chunk.section_id not in query.section_ids:
        return False
    if query.chunk_types and chunk.chunk_type not in query.chunk_types:
        return False
    if chunk.similarity_score < query.minimum_similarity:
        return False
    return True


def deduplicate_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    deduplicated: list[RetrievedChunk] = []
    for chunk in chunks:
        normalized_text = normalize_text_for_deduplication(chunk.text)
        if chunk.chunk_id in seen_ids or normalized_text in seen_text:
            continue
        seen_ids.add(chunk.chunk_id)
        seen_text.add(normalized_text)
        deduplicated.append(chunk)
    return deduplicated


def section_deduplication_key(chunk: RetrievedChunk) -> tuple[str, str]:
    if chunk.section_id.strip():
        return ("section_id", chunk.section_id.strip())
    if chunk.document_id.strip() and chunk.section_title.strip():
        normalized_title = normalize_text_for_deduplication(chunk.section_title)
        return ("document_title", f"{chunk.document_id.strip()}::{normalized_title}")
    return ("chunk_id", chunk.chunk_id)


def deduplicate_sections(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    seen_sections: set[tuple[str, str]] = set()
    deduplicated: list[RetrievedChunk] = []
    for chunk in chunks:
        key = section_deduplication_key(chunk)
        if key in seen_sections:
            continue
        seen_sections.add(key)
        deduplicated.append(chunk)
    return deduplicated
