from __future__ import annotations

from pathlib import Path

import pytest

from src.database import connect_database, initialize_database
from src.ingestion.pdf_parser import (
    PDFDocumentSummary,
    PDFPage,
    PDFParseStatus,
    ParsedPDFDocument,
    PageExtractionStatus,
    build_document_id,
)
from src.services.document_service import DocumentCategory, DocumentRecord
from src.services.structure_service import StructureService


def make_record(document_id: str = "doc", page_count: int = 10) -> DocumentRecord:
    return DocumentRecord(
        id=document_id,
        file_name="manual.pdf",
        relative_path="manual.pdf",
        category=DocumentCategory.TECHNICAL,
        file_size_bytes=100,
        modified_at="2026-01-01T00:00:00+00:00",
        file_hash="hash",
        page_count=page_count,
        total_character_count=500,
        parse_status=PDFParseStatus.SUCCESS.value,
        discovered_at="2026-01-01T00:00:00+00:00",
        last_seen_at="2026-01-01T00:00:00+00:00",
        last_parsed_at="2026-01-01T00:00:00+00:00",
        is_enabled=True,
        notes=None,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )


def make_page(text: str, number: int) -> PDFPage:
    return PDFPage("doc", "manual.pdf", "manual.pdf", number, text, len(text), PageExtractionStatus.SUCCESS, False)


def make_parsed_document() -> ParsedPDFDocument:
    pages = (
        make_page("目录\n手册 1、沟通聊天........2\n1.1 沟通技巧........3", 1),
        make_page("手册 1、沟通聊天\n正文", 2),
        make_page("1.1 沟通技巧\n正文", 3),
        make_page("第二章 客户关系\n正文", 4),
    )
    summary = PDFDocumentSummary(
        document_id="doc",
        file_name="manual.pdf",
        page_count=len(pages),
        parsed_pages=len(pages),
        failed_pages=0,
        scanned_pages=0,
        total_characters=sum(page.character_count for page in pages),
        parse_status=PDFParseStatus.SUCCESS,
    )
    return ParsedPDFDocument(summary=summary, pages=pages)


def make_sales_manual_failure_fixture() -> ParsedPDFDocument:
    pages = (
        make_page(
            "目录\n"
            "广智寄语........1\n"
            "手册1、沟通聊天........3\n"
            "提升客户信任的沟通技巧........4\n"
            "避免无意识找抽型的提问与话术........5\n"
            "提升沟通能力的提问技巧........6\n"
            "手册2、客户关系........8",
            1,
        ),
        make_page("广智寄语\n10个方法、5个步骤、100个战略，用起来了吗？\n正文内容", 2),
        make_page("手册1、沟通聊天\n1、行业上下游交换项目（很多）\n正文内容", 3),
        make_page("提升客户信任的沟通技巧\n1、扫码了解：\n2、公众号延展学习：\n3、广智本人微信（获取此文件赠好友位一个）", 4),
        make_page("避免无意识找抽型的提问与话术\n正文内容", 5),
        make_page("提升沟通能力的提问技巧\n正文内容", 6),
        make_page("正文过渡", 7),
        make_page("手册2、客户关系\n正文内容", 8),
    )
    summary = PDFDocumentSummary(
        document_id="doc",
        file_name="manual.pdf",
        page_count=len(pages),
        parsed_pages=len(pages),
        failed_pages=0,
        scanned_pages=0,
        total_characters=sum(page.character_count for page in pages),
        parse_status=PDFParseStatus.SUCCESS,
    )
    return ParsedPDFDocument(summary=summary, pages=pages)


def make_service(tmp_path: Path) -> StructureService:
    database_path = tmp_path / "database" / "test.db"
    initialize_database(database_path)
    return StructureService(database_path)


def test_document_sections_table_initialization(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"

    initialize_database(database_path)

    with connect_database(database_path) as connection:
        row = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = ? AND name = ?",
            ("table", "document_sections"),
        ).fetchone()
    assert row["name"] == "document_sections"


def test_document_sections_initialization_is_idempotent(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"

    initialize_database(database_path)
    initialize_database(database_path)

    with connect_database(database_path) as connection:
        count = connection.execute(
            "SELECT COUNT(*) AS count FROM sqlite_master WHERE type = ? AND name = ?",
            ("table", "document_sections"),
        ).fetchone()["count"]
    assert count == 1


def test_detect_structure_persists_sections(tmp_path: Path) -> None:
    service = make_service(tmp_path)

    structure = service.detect_structure(make_record(), make_parsed_document())
    sections = service.list_sections("doc")

    assert structure.sections
    assert len(sections) == len(structure.sections)
    assert any(section.title == "手册 1、沟通聊天" for section in sections)


def test_manual_section_insertion(tmp_path: Path) -> None:
    service = make_service(tmp_path)

    section = service.add_manual_section("doc", "手工章节", 1, 1, 3, None)
    stored = service.get_section(section.id)

    assert stored is not None
    assert stored.is_manual is True
    assert stored.title == "手工章节"


def test_manual_section_update(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    section = service.add_manual_section("doc", "旧标题", 1, 1, 5, None)

    updated = service.update_manual_section(section.id, "新标题", 1, 2, 5, None)

    assert updated.title == "新标题"
    assert updated.start_page == 2
    assert service.get_section(section.id).title == "新标题"  # type: ignore[union-attr]


def test_manual_section_deletion(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    section = service.add_manual_section("doc", "待删除", 1, 1, 2, None)

    service.delete_section(section.id)

    assert service.get_section(section.id) is None


def test_circular_parent_relationship_prevention(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    parent = service.add_manual_section("doc", "父章节", 1, 1, 10, None)
    child = service.add_manual_section("doc", "子章节", 2, 2, 5, parent.id)

    with pytest.raises(ValueError):
        service.update_manual_section(parent.id, "父章节", 1, 1, 10, child.id)


def test_invalid_page_range_rejection(tmp_path: Path) -> None:
    service = make_service(tmp_path)

    with pytest.raises(ValueError):
        service.add_manual_section("doc", "错误范围", 1, 5, 2, None)


def test_detection_does_not_overwrite_manual_edits_without_confirmation(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    manual = service.add_manual_section("doc", "手工保留", 1, 1, 4, None)

    service.detect_structure(make_record(), make_parsed_document(), overwrite_manual=False)
    sections = service.list_sections("doc")

    assert any(section.id == manual.id and section.title == "手工保留" for section in sections)


def test_detection_can_overwrite_manual_edits_with_confirmation(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    manual = service.add_manual_section("doc", "手工删除", 1, 1, 4, None)

    service.detect_structure(make_record(), make_parsed_document(), overwrite_manual=True)
    sections = service.list_sections("doc")

    assert all(section.id != manual.id for section in sections)


def test_stable_ids_match_parser_document_identity() -> None:
    assert build_document_id("manual.pdf") == build_document_id("manual.pdf")


def test_sales_manual_false_positive_regression(tmp_path: Path) -> None:
    service = make_service(tmp_path)

    structure = service.detect_structure(make_record(page_count=8), make_sales_manual_failure_fixture())
    sections = service.list_sections("doc")
    titles = [section.title for section in sections]

    assert "广智寄语" in titles
    assert "手册1、沟通聊天" in titles
    assert "手册2、客户关系" in titles
    assert "提升客户信任的沟通技巧" in titles
    assert "避免无意识找抽型的提问与话术" in titles
    assert "提升沟通能力的提问技巧" in titles
    assert "10个方法、5个步骤、100个战略，用起来了吗？" not in titles
    assert "1、行业上下游交换项目（很多）" not in titles
    assert "1、扫码了解：" not in titles
    assert "2、公众号延展学习：" not in titles
    assert "3、广智本人微信（获取此文件赠好友位一个）" not in titles
    assert any(not diagnostic.accepted for diagnostic in structure.diagnostics)


def test_article_titles_are_parented_under_correct_manual(tmp_path: Path) -> None:
    service = make_service(tmp_path)

    service.detect_structure(make_record(page_count=8), make_sales_manual_failure_fixture())
    sections = service.list_sections("doc")
    by_title = {section.title: section for section in sections}

    assert by_title["提升客户信任的沟通技巧"].parent_section_id == by_title["手册1、沟通聊天"].id
    assert by_title["避免无意识找抽型的提问与话术"].parent_section_id == by_title["手册1、沟通聊天"].id
