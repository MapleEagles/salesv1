from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.documents.upload_service import (
    DocumentUploadService,
    UploadCandidate,
    UploadStatus,
    atomic_write_bytes,
    duplicate_safe_path,
    sanitize_pdf_filename,
    validate_pdf_upload,
)


PDF_BYTES = b"%PDF-1.4\n%test\n"


def make_service(tmp_path: Path, max_upload_size_mb: int = 1) -> DocumentUploadService:
    documents_root = tmp_path / "documents"
    documents_root.mkdir()
    return DocumentUploadService(documents_root, max_upload_size_mb=max_upload_size_mb)


def test_normal_ascii_pdf_name_is_safe() -> None:
    assert sanitize_pdf_filename("report.pdf") == "report.pdf"


def test_unicode_pdf_name_is_preserved() -> None:
    assert sanitize_pdf_filename("胶粘剂报告.pdf") == "胶粘剂报告.pdf"


def test_traversal_attempt_is_rejected() -> None:
    with pytest.raises(ValueError, match="traversal"):
        sanitize_pdf_filename("../../secret.pdf")


def test_windows_absolute_path_is_rejected() -> None:
    with pytest.raises(ValueError, match="Absolute"):
        sanitize_pdf_filename(r"C:\temp\secret.pdf")


def test_unix_absolute_path_is_rejected() -> None:
    with pytest.raises(ValueError, match="Absolute"):
        sanitize_pdf_filename("/tmp/secret.pdf")


def test_empty_filename_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        sanitize_pdf_filename("  ")


def test_wrong_extension_is_rejected() -> None:
    with pytest.raises(ValueError, match="PDF"):
        sanitize_pdf_filename("file.exe")


def test_double_extension_is_rejected() -> None:
    with pytest.raises(ValueError, match="PDF"):
        sanitize_pdf_filename("report.pdf.exe")


def test_valid_pdf_signature_is_accepted() -> None:
    validate_pdf_upload("report.pdf", PDF_BYTES, 1024)


def test_empty_file_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        validate_pdf_upload("report.pdf", b"", 1024)


def test_invalid_pdf_signature_is_rejected() -> None:
    with pytest.raises(ValueError, match="valid PDF"):
        validate_pdf_upload("report.pdf", b"not a pdf", 1024)


def test_size_limit_exceeded_is_rejected() -> None:
    with pytest.raises(ValueError, match="size limit"):
        validate_pdf_upload("report.pdf", PDF_BYTES, 4)


def test_uppercase_pdf_extension_is_accepted() -> None:
    assert sanitize_pdf_filename("REPORT.PDF") == "REPORT.PDF"
    validate_pdf_upload("REPORT.PDF", PDF_BYTES, 1024)


def test_duplicate_safe_path_uses_original_name_first(tmp_path: Path) -> None:
    upload_dir = tmp_path / "uploaded"
    upload_dir.mkdir()

    assert duplicate_safe_path(upload_dir, "report.pdf") == upload_dir / "report.pdf"


def test_duplicate_safe_path_uses_incrementing_names(tmp_path: Path) -> None:
    upload_dir = tmp_path / "uploaded"
    upload_dir.mkdir()
    (upload_dir / "report.pdf").write_bytes(PDF_BYTES)
    (upload_dir / "report (1).pdf").write_bytes(PDF_BYTES)

    assert duplicate_safe_path(upload_dir, "report.pdf") == upload_dir / "report (2).pdf"


def test_existing_file_is_not_overwritten(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    first = service.import_one(UploadCandidate("report.pdf", PDF_BYTES))
    second = service.import_one(UploadCandidate("report.pdf", b"%PDF-1.4\nsecond\n"))

    assert first.final_filename == "report.pdf"
    assert second.final_filename == "report (1).pdf"
    assert (service.upload_directory / "report.pdf").read_bytes() == PDF_BYTES


def test_successful_atomic_write(tmp_path: Path) -> None:
    target = tmp_path / "target.pdf"

    atomic_write_bytes(target, PDF_BYTES)

    assert target.read_bytes() == PDF_BYTES


def test_import_target_remains_within_uploaded_directory(tmp_path: Path) -> None:
    service = make_service(tmp_path)

    result = service.import_one(UploadCandidate("safe.pdf", PDF_BYTES))

    assert result.status == UploadStatus.IMPORTED
    assert result.relative_path == "uploaded/safe.pdf"
    assert (service.upload_directory / "safe.pdf").resolve().parent == service.upload_directory.resolve()


def test_temporary_file_cleanup_on_simulated_failure(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "target.pdf"

    def fail_link(source: Path, destination: Path) -> None:
        raise OSError("link failed")

    def fail_rename(self: Path, target_path: Path) -> Path:
        raise OSError("rename failed")

    monkeypatch.setattr(os, "link", fail_link)
    monkeypatch.setattr(Path, "rename", fail_rename)

    with pytest.raises(OSError):
        atomic_write_bytes(target, PDF_BYTES)

    assert not target.exists()
    assert list(tmp_path.glob(".target.pdf.*.tmp")) == []


def test_batch_partial_success_with_tmp_path(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    result = service.import_batch(
        [
            UploadCandidate("valid-a.pdf", PDF_BYTES),
            UploadCandidate("empty.pdf", b""),
            UploadCandidate("valid-b.pdf", PDF_BYTES),
            UploadCandidate("fake.pdf", b"not a pdf"),
        ]
    )

    assert result.successful_count == 2
    assert result.rejected_count == 2
    assert result.failed_count == 0
    assert result.should_synchronize is True
    assert result.successful_relative_paths == ("uploaded/valid-a.pdf", "uploaded/valid-b.pdf")


def test_all_rejected_batch_should_not_synchronize(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    result = service.import_batch(
        [
            UploadCandidate("empty.pdf", b""),
            UploadCandidate("file.exe", b"not a pdf"),
        ]
    )

    assert result.successful_count == 0
    assert result.rejected_count == 2
    assert result.should_synchronize is False
