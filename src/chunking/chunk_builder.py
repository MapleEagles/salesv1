from __future__ import annotations

import logging
import re

from src.chunking.block_detector import segment_text_units
from src.chunking.models import (
    ChunkBuildResult,
    ChunkQualityStatus,
    ChunkType,
    ChunkingConfig,
    KnowledgeChunk,
    SectionChunkDebug,
    TextUnit,
    content_hash,
    stable_chunk_id,
)
from src.chunking.preprocessor import detect_repeated_lines, section_text_from_pages
from src.chunking.validator import validate_chunk
from src.ingestion.pdf_parser import ParsedPDFDocument
from src.structure.models import DocumentSection


logger = logging.getLogger(__name__)


SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；.!?;])")


class ChunkBuilder:
    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()

    def build(self, parsed_document: ParsedPDFDocument, sections: list[DocumentSection]) -> ChunkBuildResult:
        repeated_lines = detect_repeated_lines(parsed_document.pages)
        leaf_sections = select_leaf_sections(sections)
        chunks: list[KnowledgeChunk] = []
        debug: list[SectionChunkDebug] = []
        warnings: list[str] = []
        seen_hashes: set[str] = set()
        chunk_order = 0
        skipped_sections = 0
        invalid_chunks = 0
        chunker_input_characters = 0
        candidate_count = 0
        filtered_empty = 0
        filtered_by_size = 0
        filtered_duplicate = 0

        logger.info(
            "Chunker start: document_id=%s pages=%s source_characters=%s sections=%s leaf_sections=%s",
            parsed_document.summary.document_id,
            parsed_document.summary.page_count,
            parsed_document.summary.total_characters,
            len(sections),
            len(leaf_sections),
        )

        for section in sorted(leaf_sections, key=lambda item: (item.start_page, item.level, item.order_index)):
            text = section_text_from_pages(parsed_document.pages, section, repeated_lines)
            chunker_input_characters += len(text)
            units = segment_text_units(text, section.start_page, section.end_page)
            produced = self._chunks_for_section(parsed_document.summary.document_id, section, units, chunk_order, seen_hashes)
            candidate_count += len(produced)
            chunk_order += len(produced)
            valid_chunks = [chunk for chunk in produced if chunk.quality_status != ChunkQualityStatus.INVALID]
            invalid_chunks += len(produced) - len(valid_chunks)
            filtered_empty += sum(1 for chunk in produced if "empty_content" in chunk.quality_flags)
            filtered_by_size += sum(1 for chunk in produced if "too_long" in chunk.quality_flags)
            filtered_duplicate += 0
            chunks.extend(valid_chunks)
            if not valid_chunks:
                skipped_sections += 1
            quality_warnings = tuple(flag for chunk in produced for flag in chunk.quality_flags)
            debug.append(
                SectionChunkDebug(
                    section.id,
                    section.title,
                    f"{section.start_page}-{section.end_page}",
                    len(text),
                    len(units),
                    sum(1 for unit in units if unit.unit_type == ChunkType.LIST),
                    sum(1 for unit in units if unit.unit_type == ChunkType.TABLE_LIKE),
                    len(valid_chunks),
                    "no valid chunks" if not valid_chunks else None,
                    quality_warnings,
                )
            )
            warnings.extend(f"{section.title}: {flag}" for flag in quality_warnings)

        logger.info(
            "Chunker complete: document_id=%s input_characters=%s candidate_count=%s filtered_empty=%s filtered_by_size=%s filtered_duplicate=%s final_chunk_count=%s invalid_chunks=%s",
            parsed_document.summary.document_id,
            chunker_input_characters,
            candidate_count,
            filtered_empty,
            filtered_by_size,
            filtered_duplicate,
            len(chunks),
            invalid_chunks,
        )

        return ChunkBuildResult(
            document_id=parsed_document.summary.document_id,
            total_sections=len(sections),
            processed_sections=len(leaf_sections),
            total_chunks=len(chunks),
            skipped_sections=skipped_sections,
            invalid_chunks=invalid_chunks,
            warnings=tuple(warnings),
            chunks=tuple(chunks),
            debug=tuple(debug),
        )

    def _chunks_for_section(
        self,
        document_id: str,
        section: DocumentSection,
        units: list[TextUnit],
        starting_order: int,
        seen_hashes: set[str],
    ) -> list[KnowledgeChunk]:
        if not units:
            return []
        full_text = "\n\n".join(unit.content for unit in units).strip()
        if len(full_text) <= self.config.soft_maximum_character_count:
            return [self._make_chunk(document_id, section, starting_order, ChunkType.SECTION, full_text, section.start_page, section.end_page, seen_hashes)]

        chunks: list[KnowledgeChunk] = []
        current_units: list[TextUnit] = []
        current_length = 0
        order = starting_order
        for unit in units:
            if len(unit.content) > self.config.hard_maximum_character_count:
                if current_units:
                    chunks.append(self._make_group_chunk(document_id, section, order, current_units, seen_hashes))
                    order += 1
                    current_units = []
                    current_length = 0
                split_type = unit.unit_type if unit.unit_type in {ChunkType.LIST, ChunkType.TABLE_LIKE} else ChunkType.FALLBACK
                for text_part in split_oversized_unit(unit, self.config):
                    chunks.append(self._make_chunk(document_id, section, order, split_type, text_part, unit.start_page, unit.end_page, seen_hashes, forced_split=True))
                    order += 1
                continue
            if current_units and current_length + len(unit.content) > self.config.target_character_count:
                chunks.append(self._make_group_chunk(document_id, section, order, current_units, seen_hashes))
                order += 1
                current_units = []
                current_length = 0
            current_units.append(unit)
            current_length += len(unit.content)
        if current_units:
            chunks.append(self._make_group_chunk(document_id, section, order, current_units, seen_hashes))
        return chunks

    def _make_group_chunk(
        self,
        document_id: str,
        section: DocumentSection,
        order: int,
        units: list[TextUnit],
        seen_hashes: set[str],
    ) -> KnowledgeChunk:
        content = "\n\n".join(unit.content for unit in units).strip()
        return self._make_chunk(document_id, section, order, dominant_type(units), content, min(unit.start_page for unit in units), max(unit.end_page for unit in units), seen_hashes)

    def _make_chunk(
        self,
        document_id: str,
        section: DocumentSection,
        order: int,
        chunk_type: ChunkType,
        content: str,
        start_page: int,
        end_page: int,
        seen_hashes: set[str],
        forced_split: bool = False,
    ) -> KnowledgeChunk:
        digest = content_hash(content)
        duplicate = digest in seen_hashes
        seen_hashes.add(digest)
        quality = validate_chunk(content, start_page, end_page, self.config, forced_split=forced_split, duplicate=duplicate)
        return KnowledgeChunk(
            id=stable_chunk_id(document_id, section.id, order, digest),
            document_id=document_id,
            section_id=section.id,
            chunk_order=order,
            chunk_type=chunk_type,
            title=section.title,
            content=content,
            start_page=start_page,
            end_page=end_page,
            character_count=quality.character_count,
            token_estimate=quality.token_estimate,
            content_hash=digest,
            quality_status=quality.quality_status,
            quality_flags=quality.flags,
        )


def select_leaf_sections(sections: list[DocumentSection]) -> list[DocumentSection]:
    parent_ids = {section.parent_section_id for section in sections if section.parent_section_id}
    return [section for section in sections if section.id not in parent_ids]


def dominant_type(units: list[TextUnit]) -> ChunkType:
    if units and all(unit.unit_type == ChunkType.LIST for unit in units):
        return ChunkType.LIST
    if units and all(unit.unit_type == ChunkType.TABLE_LIKE for unit in units):
        return ChunkType.TABLE_LIKE
    return ChunkType.PARAGRAPH_GROUP


def split_oversized_text(text: str, config: ChunkingConfig) -> list[str]:
    sentences = [sentence for sentence in SENTENCE_SPLIT_RE.split(text) if sentence.strip()]
    pieces: list[str] = []
    current = ""
    for sentence in sentences or [text]:
        if current and len(current) + len(sentence) > config.hard_maximum_character_count:
            pieces.append(current.strip())
            overlap = current[-config.fallback_overlap :]
            current = f"{overlap}{sentence}"
        else:
            current += sentence
    if current.strip():
        pieces.append(current.strip())
    final: list[str] = []
    for piece in pieces:
        if len(piece) <= config.hard_maximum_character_count:
            final.append(piece)
        else:
            for index in range(0, len(piece), config.hard_maximum_character_count - config.fallback_overlap):
                final.append(piece[index : index + config.hard_maximum_character_count])
    return final


def split_oversized_unit(unit: TextUnit, config: ChunkingConfig) -> list[str]:
    if unit.unit_type not in {ChunkType.LIST, ChunkType.TABLE_LIKE}:
        return split_oversized_text(unit.content, config)
    lines = [line for line in unit.content.splitlines() if line.strip()]
    pieces: list[str] = []
    current: list[str] = []
    current_length = 0
    for line in lines:
        if current and current_length + len(line) > config.hard_maximum_character_count:
            pieces.append("\n".join(current))
            current = []
            current_length = 0
        current.append(line)
        current_length += len(line) + 1
    if current:
        pieces.append("\n".join(current))
    return pieces
