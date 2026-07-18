from __future__ import annotations

from pathlib import Path

import pytest

from src.database import connect_database, initialize_database
from src.ingestion.pdf_parser import PDFDocumentSummary, PDFPage, PDFParseStatus, ParsedPDFDocument, PageExtractionStatus
from src.services.chunk_service import ChunkService
from src.services.structure_service import StructureService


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
