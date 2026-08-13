from __future__ import annotations

from pathlib import Path

import pytest

from src.database import connect_database, initialize_database
from src.ingestion.pdf_parser import PDFDocumentSummary, PDFPage, PDFParseStatus, ParsedPDFDocument, PageExtractionStatus
from src.services.document_service import DocumentCategory, DocumentRecord
from src.services.chunk_service import ChunkService
from src.services.structure_service import StructureService
from src.structure.models import SectionSourceType


def page(document_id: str, text: str, number: int) -> PDFPage:
    return PDFPage(document_id, "manual.pdf", "manual.pdf", number, text, len(text), PageExtractionStatus.SUCCESS, False)


def parsed(document_id: str, pages: tuple[PDFPage, ...]) -> ParsedPDFDocument:
    return ParsedPDFDocument(
        PDFDocumentSummary(document_id, "manual.pdf", len(pages), len(pages), 0, 0, sum(page.character_count for page in pages), PDFParseStatus.SUCCESS),
        pages,
    )


def make_services(tmp_path: Path) -> tuple[StructureService, ChunkService]:
    database_path = tmp_path / "database" / "test.db"
    initialize_database(database_path)
    return StructureService(database_path), ChunkService(database_path)


def make_document(document_id: str) -> DocumentRecord:
    now = "2026-01-01T00:00:00+00:00"
    return DocumentRecord(
        id=document_id,
        file_name=f"{document_id}.pdf",
        relative_path=f"{document_id}.pdf",
        category=DocumentCategory.TECHNICAL,
        file_size_bytes=1,
        modified_at=now,
        file_hash=f"hash-{document_id}",
        page_count=None,
        total_character_count=None,
        parse_status="UNPARSED",
        discovered_at=now,
        last_seen_at=now,
        last_parsed_at=None,
        is_enabled=True,
        notes=None,
        created_at=now,
        updated_at=now,
    )


def text_pages_with_total_characters(document_id: str, total_characters: int, page_count: int) -> tuple[PDFPage, ...]:
    base = "local adhesive engineer parsed text without headings. "
    text = (base * ((total_characters // len(base)) + 1))[:total_characters]
    base_length = total_characters // page_count
    remainder = total_characters % page_count
    pages: list[PDFPage] = []
    offset = 0
    for index in range(1, page_count + 1):
        length = base_length + (1 if index <= remainder else 0)
        page_text = text[offset : offset + length]
        pages.append(page(document_id, page_text, index))
        offset += length
    return tuple(pages)


def test_knowledge_chunks_table_initialization(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"

    initialize_database(database_path)

    with connect_database(database_path) as connection:
        row = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = ? AND name = ?",
            ("table", "knowledge_chunks"),
        ).fetchone()
    assert row["name"] == "knowledge_chunks"


def test_knowledge_chunks_initialization_is_idempotent(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"

    initialize_database(database_path)
    initialize_database(database_path)

    with connect_database(database_path) as connection:
        count = connection.execute(
            "SELECT COUNT(*) AS count FROM sqlite_master WHERE type = ? AND name = ?",
            ("table", "knowledge_chunks"),
        ).fetchone()["count"]
    assert count == 1


def test_build_chunks_persists_for_document(tmp_path: Path) -> None:
    structure_service, chunk_service = make_services(tmp_path)
    structure_service.add_manual_section("doc", "章节", 1, 1, 1, None)

    result = chunk_service.build_chunks_for_document(parsed("doc", (page("doc", "章节正文内容" * 30, 1),)))
    stored = chunk_service.list_chunks("doc")

    assert result.total_chunks == 1
    assert len(stored) == 1
    assert stored[0].document_id == "doc"


def test_unstructured_ten_page_pdf_with_4427_characters_produces_chunks(tmp_path: Path) -> None:
    structure_service, chunk_service = make_services(tmp_path)
    parsed_document = parsed("doc", text_pages_with_total_characters("doc", 4427, 10))
    structure = structure_service.detect_structure(make_document("doc"), parsed_document)

    result = chunk_service.build_chunks_for_document(parsed_document)
    stored = chunk_service.list_chunks("doc")
    sections = structure_service.list_sections("doc")

    assert parsed_document.summary.total_characters == 4427
    assert structure.status.value == "SUCCESS"
    assert len(sections) == 1
    assert sections[0].source_type == SectionSourceType.INFERRED
    assert result.total_chunks > 0
    assert len(stored) == result.total_chunks
    assert sum(chunk.character_count for chunk in stored) > 0


def test_transactional_replacement_replaces_automatic_chunks(tmp_path: Path) -> None:
    structure_service, chunk_service = make_services(tmp_path)
    structure_service.add_manual_section("doc", "章节", 1, 1, 1, None)

    chunk_service.build_chunks_for_document(parsed("doc", (page("doc", "第一次内容" * 30, 1),)))
    first = chunk_service.list_chunks("doc")[0]
    chunk_service.build_chunks_for_document(parsed("doc", (page("doc", "第二次内容" * 30, 1),)))
    second = chunk_service.list_chunks("doc")[0]

    assert len(chunk_service.list_chunks("doc")) == 1
    assert first.content_hash != second.content_hash


def test_rebuild_preserves_manual_chunks(tmp_path: Path) -> None:
    structure_service, chunk_service = make_services(tmp_path)
    section = structure_service.add_manual_section("doc", "章节", 1, 1, 1, None)
    manual = chunk_service.add_manual_chunk("doc", section.id, "手工", "手工内容" * 30, 1, 1)

    chunk_service.build_chunks_for_document(parsed("doc", (page("doc", "自动内容" * 30, 1),)), overwrite_manual=False)
    chunks = chunk_service.list_chunks("doc")

    assert any(chunk.id == manual.id and chunk.is_manual for chunk in chunks)
    assert any(not chunk.is_manual for chunk in chunks)


def test_manual_add_update_delete(tmp_path: Path) -> None:
    structure_service, chunk_service = make_services(tmp_path)
    section = structure_service.add_manual_section("doc", "章节", 1, 1, 1, None)

    chunk = chunk_service.add_manual_chunk("doc", section.id, "标题", "手工内容" * 30, 1, 1)
    updated = chunk_service.update_manual_chunk(chunk.id, "新标题", "更新内容" * 30, 1, 1)
    chunk_service.delete_manual_chunk(updated.id)

    assert updated.title == "新标题"
    assert chunk_service.get_chunk(updated.id) is None


def test_chunks_for_one_document_do_not_affect_another(tmp_path: Path) -> None:
    structure_service, chunk_service = make_services(tmp_path)
    structure_service.add_manual_section("doc1", "章节1", 1, 1, 1, None)
    structure_service.add_manual_section("doc2", "章节2", 1, 1, 1, None)

    chunk_service.build_chunks_for_document(parsed("doc1", (page("doc1", "文档一" * 50, 1),)))
    chunk_service.build_chunks_for_document(parsed("doc2", (page("doc2", "文档二" * 50, 1),)))
    chunk_service.delete_automatic_chunks_for_document("doc1")

    assert chunk_service.list_chunks("doc1") == []
    assert len(chunk_service.list_chunks("doc2")) == 1


def test_invalid_manual_chunk_rejected(tmp_path: Path) -> None:
    structure_service, chunk_service = make_services(tmp_path)
    section = structure_service.add_manual_section("doc", "章节", 1, 1, 1, None)

    with pytest.raises(ValueError):
        chunk_service.add_manual_chunk("doc", section.id, "空", "", 1, 1)
