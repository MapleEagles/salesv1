from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.documents.lifecycle_service import DocumentLifecycleService, LifecycleOperationStatus
from src.services.document_service import DocumentCategory, DocumentRecord, DocumentService, category_to_value


PDF_BYTES = b"%PDF-1.4\n%lifecycle\n"


def make_document(
    relative_path: str,
    *,
    document_id: str = "doc-1",
    category: DocumentCategory | str = DocumentCategory.UNCATEGORIZED,
    enabled: bool = True,
) -> DocumentRecord:
    return DocumentRecord(
        id=document_id,
        file_name=Path(relative_path).name,
        relative_path=relative_path,
        category=category,
        file_size_bytes=len(PDF_BYTES),
        modified_at="2026-01-01T00:00:00+00:00",
        file_hash="hash",
        page_count=None,
        total_character_count=None,
        parse_status="UNPARSED",
        discovered_at="2026-01-01T00:00:00+00:00",
        last_seen_at="2026-01-01T00:00:00+00:00",
        last_parsed_at=None,
        is_enabled=enabled,
        notes=None,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )


def make_service(tmp_path: Path) -> tuple[DocumentService, DocumentLifecycleService]:
    documents_dir = tmp_path / "documents"
    database_path = tmp_path / "database" / "test.db"
    documents_dir.mkdir(parents=True)
    document_service = DocumentService(database_path, documents_dir)
    return document_service, DocumentLifecycleService(document_service)


def write_pdf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PDF_BYTES)


def test_uploaded_pdf_is_deletable(tmp_path: Path) -> None:
    document_service, lifecycle = make_service(tmp_path)
    write_pdf(document_service.documents_dir / "uploaded" / "file.pdf")
    document = make_document("uploaded/file.pdf")

    assert lifecycle.resolve_deletable_document_path(document).name == "file.pdf"
    assert lifecycle.can_delete_document(document) is True


def test_non_uploaded_pdf_is_not_deletable(tmp_path: Path) -> None:
    document_service, lifecycle = make_service(tmp_path)
    write_pdf(document_service.documents_dir / "01_sales_manuals" / "file.pdf")

    assert lifecycle.can_delete_document(make_document("01_sales_manuals/file.pdf")) is False


def test_traversal_delete_path_is_rejected(tmp_path: Path) -> None:
    _, lifecycle = make_service(tmp_path)

    with pytest.raises(ValueError):
        lifecycle.resolve_deletable_document_path(make_document("uploaded/../file.pdf"))


def test_windows_absolute_delete_path_is_rejected(tmp_path: Path) -> None:
    _, lifecycle = make_service(tmp_path)

    with pytest.raises(ValueError):
        lifecycle.resolve_deletable_document_path(make_document(r"C:\temp\file.pdf"))


def test_unix_absolute_delete_path_is_rejected(tmp_path: Path) -> None:
    _, lifecycle = make_service(tmp_path)

    with pytest.raises(ValueError):
        lifecycle.resolve_deletable_document_path(make_document("/tmp/file.pdf"))


def test_directory_delete_path_is_rejected(tmp_path: Path) -> None:
    document_service, lifecycle = make_service(tmp_path)
    (document_service.documents_dir / "uploaded" / "folder.pdf").mkdir(parents=True)

    with pytest.raises(ValueError):
        lifecycle.resolve_deletable_document_path(make_document("uploaded/folder.pdf"))


def test_non_pdf_delete_path_is_rejected(tmp_path: Path) -> None:
    document_service, lifecycle = make_service(tmp_path)
    (document_service.documents_dir / "uploaded" / "file.txt").parent.mkdir(parents=True)
    (document_service.documents_dir / "uploaded" / "file.txt").write_text("x", encoding="utf-8")

    with pytest.raises(ValueError):
        lifecycle.resolve_deletable_document_path(make_document("uploaded/file.txt"))


def test_symlink_escape_is_rejected_where_supported(tmp_path: Path) -> None:
    document_service, lifecycle = make_service(tmp_path)
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(PDF_BYTES)
    link = document_service.documents_dir / "uploaded" / "link.pdf"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks are not available in this environment.")

    with pytest.raises(ValueError):
        lifecycle.resolve_deletable_document_path(make_document("uploaded/link.pdf"))


def test_uploaded_pdf_successfully_deleted(tmp_path: Path) -> None:
    document_service, lifecycle = make_service(tmp_path)
    path = document_service.documents_dir / "uploaded" / "file.pdf"
    write_pdf(path)

    result = lifecycle.delete_uploaded_document(make_document("uploaded/file.pdf"))

    assert result.success is True
    assert result.status == LifecycleOperationStatus.SUCCESS
    assert not path.exists()


def test_non_uploaded_pdf_cannot_be_deleted(tmp_path: Path) -> None:
    document_service, lifecycle = make_service(tmp_path)
    path = document_service.documents_dir / "01_sales_manuals" / "file.pdf"
    write_pdf(path)

    result = lifecycle.delete_uploaded_document(make_document("01_sales_manuals/file.pdf"))

    assert result.success is False
    assert path.exists()


def test_missing_uploaded_file_handled_safely(tmp_path: Path) -> None:
    _, lifecycle = make_service(tmp_path)

    result = lifecycle.delete_uploaded_document(make_document("uploaded/missing.pdf"))

    assert result.success is False
    assert "missing" in result.message


def test_enabled_state_updates_successfully(tmp_path: Path) -> None:
    document_service, lifecycle = make_service(tmp_path)
    write_pdf(document_service.documents_dir / "uploaded" / "file.pdf")
    document_service.synchronize()
    document = document_service.list_documents()[0]

    result = lifecycle.update_document_enabled(document, False)
    updated = document_service.get_document(document.id)

    assert result.success is True
    assert result.index_marked_stale is True
    assert updated is not None
    assert updated.is_enabled is False


def test_disabled_state_updates_successfully(tmp_path: Path) -> None:
    document_service, lifecycle = make_service(tmp_path)
    write_pdf(document_service.documents_dir / "uploaded" / "file.pdf")
    document_service.synchronize()
    document = document_service.list_documents()[0]
    lifecycle.update_document_enabled(document, False)
    disabled = document_service.get_document(document.id)
    assert disabled is not None

    result = lifecycle.update_document_enabled(disabled, True)

    assert result.success is True
    assert document_service.get_document(document.id).is_enabled is True


def test_repeated_same_state_update_is_unchanged(tmp_path: Path) -> None:
    document_service, lifecycle = make_service(tmp_path)
    write_pdf(document_service.documents_dir / "uploaded" / "file.pdf")
    document_service.synchronize()
    document = document_service.list_documents()[0]

    result = lifecycle.update_document_enabled(document, True)

    assert result.status == LifecycleOperationStatus.UNCHANGED
    assert result.index_marked_stale is False


def test_valid_category_update_preserves_relative_path_and_file(tmp_path: Path) -> None:
    document_service, lifecycle = make_service(tmp_path)
    path = document_service.documents_dir / "uploaded" / "file.pdf"
    write_pdf(path)
    document_service.synchronize()
    document = document_service.list_documents()[0]

    result = lifecycle.update_document_category(document, "technical")
    updated = document_service.get_document(document.id)

    assert result.success is True
    assert result.index_marked_stale is True
    assert updated is not None
    assert category_to_value(updated.category) == "technical"
    assert updated.relative_path == document.relative_path
    assert path.exists()


def test_unicode_category_is_accepted(tmp_path: Path) -> None:
    document_service, lifecycle = make_service(tmp_path)
    write_pdf(document_service.documents_dir / "uploaded" / "file.pdf")
    document_service.synchronize()
    document = document_service.list_documents()[0]

    lifecycle.update_document_category(document, "客户资料")

    updated = document_service.get_document(document.id)
    assert updated is not None
    assert category_to_value(updated.category) == "客户资料"


def test_category_whitespace_is_trimmed(tmp_path: Path) -> None:
    document_service, lifecycle = make_service(tmp_path)
    write_pdf(document_service.documents_dir / "uploaded" / "file.pdf")
    document_service.synchronize()
    document = document_service.list_documents()[0]

    lifecycle.update_document_category(document, "  custom  ")

    updated = document_service.get_document(document.id)
    assert updated is not None
    assert category_to_value(updated.category) == "custom"


def test_blank_category_is_rejected(tmp_path: Path) -> None:
    document_service, lifecycle = make_service(tmp_path)
    document = make_document("uploaded/file.pdf")

    result = lifecycle.update_document_category(document, "   ")

    assert result.success is False
    assert result.index_marked_stale is False


def test_delete_sync_and_stale_are_external_to_service(tmp_path: Path) -> None:
    document_service, lifecycle = make_service(tmp_path)
    write_pdf(document_service.documents_dir / "uploaded" / "file.pdf")
    document_service.synchronize()
    document = document_service.list_documents()[0]

    result = lifecycle.delete_uploaded_document(document)
    summary = document_service.synchronize()

    assert result.index_marked_stale is True
    assert summary.missing == 1
