from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from src.database import connect_database, initialize_database
from src.ingestion.pdf_parser import PDFDocumentSummary, PDFParseStatus, ParsedPDFDocument, build_document_id
from src.services.document_service import (
    DocumentCategory,
    DocumentService,
    StoredParseStatus,
    hash_file,
    infer_category,
)


def make_service(tmp_path: Path) -> DocumentService:
    documents_dir = tmp_path / "documents"
    database_path = tmp_path / "database" / "test.db"
    documents_dir.mkdir(parents=True)
    return DocumentService(database_path=database_path, documents_dir=documents_dir)


def write_pdf_bytes(path: Path, content: bytes = b"%PDF-1.4\n%local test pdf\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def touch_newer(path: Path, seconds: int = 2) -> None:
    current = path.stat().st_mtime
    os.utime(path, (current + seconds, current + seconds))


def test_database_initialization_creates_documents_table(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"

    initialize_database(database_path)

    with connect_database(database_path) as connection:
        row = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = ? AND name = ?",
            ("table", "documents"),
        ).fetchone()

    assert row["name"] == "documents"


def test_database_initialization_is_idempotent(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"

    initialize_database(database_path)
    initialize_database(database_path)

    with connect_database(database_path) as connection:
        table_count = connection.execute(
            "SELECT COUNT(*) AS count FROM sqlite_master WHERE type = ? AND name = ?",
            ("table", "documents"),
        ).fetchone()["count"]

    assert table_count == 1


def test_category_inference_from_supported_folders() -> None:
    expected = {
        "01_sales_manuals/example.pdf": DocumentCategory.SALES_MANUAL,
        "02_sales_courses/example.pdf": DocumentCategory.SALES_COURSE,
        "03_products/example.pdf": DocumentCategory.PRODUCT,
        "04_technical/example.pdf": DocumentCategory.TECHNICAL,
        "05_standards/example.pdf": DocumentCategory.STANDARD,
        "06_cases/example.pdf": DocumentCategory.CASE,
    }

    for relative_path, category in expected.items():
        assert infer_category(relative_path) == category


def test_unknown_folder_maps_to_uncategorized() -> None:
    assert infer_category("supplier/example.pdf") == DocumentCategory.UNCATEGORIZED
    assert infer_category("root.pdf") == DocumentCategory.UNCATEGORIZED


def test_file_hash_changes_when_content_changes(tmp_path: Path) -> None:
    pdf_path = tmp_path / "document.pdf"
    write_pdf_bytes(pdf_path, b"first content")
    first_hash = hash_file(pdf_path)

    write_pdf_bytes(pdf_path, b"second content")
    second_hash = hash_file(pdf_path)

    assert first_hash != second_hash


def test_file_hash_stays_same_for_unchanged_content(tmp_path: Path) -> None:
    pdf_path = tmp_path / "document.pdf"
    write_pdf_bytes(pdf_path, b"same content")

    assert hash_file(pdf_path) == hash_file(pdf_path)


def test_new_file_synchronization_inserts_record(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    write_pdf_bytes(service.documents_dir / "03_products" / "product.pdf")

    summary = service.synchronize()
    documents = service.list_documents()

    assert summary.added == 1
    assert len(documents) == 1
    assert documents[0].relative_path == "03_products/product.pdf"
    assert documents[0].category == DocumentCategory.PRODUCT
    assert documents[0].parse_status == StoredParseStatus.UNPARSED.value


def test_resynchronization_does_not_create_duplicates(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    write_pdf_bytes(service.documents_dir / "document.pdf")

    service.synchronize()
    summary = service.synchronize()

    assert summary.unchanged == 1
    assert len(service.list_documents()) == 1


def test_changed_file_updates_file_hash_and_metadata(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    pdf_path = service.documents_dir / "document.pdf"
    write_pdf_bytes(pdf_path, b"first")
    service.synchronize()
    original = service.list_documents()[0]

    write_pdf_bytes(pdf_path, b"second content is larger")
    touch_newer(pdf_path)
    summary = service.synchronize()
    updated = service.list_documents()[0]

    assert summary.changed == 1
    assert updated.file_hash != original.file_hash
    assert updated.file_size_bytes != original.file_size_bytes


def test_missing_file_is_marked_disabled_not_deleted(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    pdf_path = service.documents_dir / "document.pdf"
    write_pdf_bytes(pdf_path)
    service.synchronize()

    pdf_path.unlink()
    summary = service.synchronize()
    documents = service.list_documents()

    assert summary.missing == 1
    assert len(documents) == 1
    assert documents[0].is_enabled is False


def test_manual_category_update_persists(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    write_pdf_bytes(service.documents_dir / "document.pdf")
    service.synchronize()
    document = service.list_documents()[0]

    service.update_editable_fields(document.id, DocumentCategory.TECHNICAL, True, None)
    updated = service.get_document(document.id)

    assert updated is not None
    assert updated.category == DocumentCategory.TECHNICAL


def test_notes_update_persists(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    write_pdf_bytes(service.documents_dir / "document.pdf")
    service.synchronize()
    document = service.list_documents()[0]

    service.update_editable_fields(document.id, document.category, True, "Check supplier revision.")
    updated = service.get_document(document.id)

    assert updated is not None
    assert updated.notes == "Check supplier revision."


def test_parse_metadata_update_persists(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    write_pdf_bytes(service.documents_dir / "document.pdf")
    service.synchronize()
    document = service.list_documents()[0]
    summary = PDFDocumentSummary(
        document_id=build_document_id("document.pdf"),
        file_name="document.pdf",
        page_count=3,
        parsed_pages=3,
        failed_pages=0,
        scanned_pages=0,
        total_characters=1200,
        parse_status=PDFParseStatus.SUCCESS,
    )

    service.update_parse_metadata(ParsedPDFDocument(summary=summary, pages=()))
    updated = service.get_document(document.id)

    assert updated is not None
    assert updated.page_count == 3
    assert updated.total_character_count == 1200
    assert updated.parse_status == PDFParseStatus.SUCCESS.value
    assert updated.last_parsed_at is not None


def test_user_controlled_values_are_parameterized(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    write_pdf_bytes(service.documents_dir / "safe.pdf")
    service.synchronize()

    documents = service.list_documents(filename_keyword="%' OR 1=1; DROP TABLE documents; --")

    assert documents == []
    with connect_database(service.database_path) as connection:
        count = connection.execute("SELECT COUNT(*) AS count FROM documents").fetchone()["count"]
    assert count == 1


def test_no_duplicate_rows_for_same_relative_path(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    write_pdf_bytes(service.documents_dir / "05_standards" / "standard.pdf")

    service.synchronize()
    service.synchronize()

    with sqlite3.connect(service.database_path) as connection:
        count = connection.execute("SELECT COUNT(*) FROM documents WHERE relative_path = ?", ("05_standards/standard.pdf",)).fetchone()[0]
    assert count == 1
