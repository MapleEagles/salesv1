from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath, PureWindowsPath


UPLOAD_SUBDIRECTORY = "uploaded"
PDF_SIGNATURE = b"%PDF-"


class UploadStatus(str, Enum):
    IMPORTED = "Imported"
    REJECTED = "Rejected"
    FAILED = "Failed"


@dataclass(frozen=True)
class UploadCandidate:
    filename: str
    content: bytes


@dataclass(frozen=True)
class UploadedDocumentResult:
    original_filename: str
    status: UploadStatus
    final_filename: str | None = None
    relative_path: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class UploadBatchResult:
    results: tuple[UploadedDocumentResult, ...]

    @property
    def successful_count(self) -> int:
        return sum(1 for result in self.results if result.status == UploadStatus.IMPORTED)

    @property
    def rejected_count(self) -> int:
        return sum(1 for result in self.results if result.status == UploadStatus.REJECTED)

    @property
    def failed_count(self) -> int:
        return sum(1 for result in self.results if result.status == UploadStatus.FAILED)

    @property
    def should_synchronize(self) -> bool:
        return self.successful_count > 0

    @property
    def successful_relative_paths(self) -> tuple[str, ...]:
        return tuple(result.relative_path for result in self.results if result.relative_path is not None)


class DocumentUploadService:
    def __init__(
        self,
        documents_root: Path,
        max_upload_size_mb: int = 25,
        upload_subdirectory: str = UPLOAD_SUBDIRECTORY,
    ) -> None:
        self.documents_root = documents_root
        self.max_upload_size_bytes = max_upload_size_mb * 1024 * 1024
        self.upload_subdirectory = upload_subdirectory

    @property
    def upload_directory(self) -> Path:
        return self.documents_root / self.upload_subdirectory

    def import_batch(self, candidates: list[UploadCandidate]) -> UploadBatchResult:
        results: list[UploadedDocumentResult] = []
        for candidate in candidates:
            results.append(self.import_one(candidate))
        return UploadBatchResult(tuple(results))

    def import_one(self, candidate: UploadCandidate) -> UploadedDocumentResult:
        try:
            safe_name = sanitize_pdf_filename(candidate.filename)
            validate_pdf_upload(safe_name, candidate.content, self.max_upload_size_bytes)
            target_dir = self._ensure_upload_directory()
            target_path = duplicate_safe_path(target_dir, safe_name)
            self._assert_within_upload_directory(target_path)
            atomic_write_bytes(target_path, candidate.content)
            return UploadedDocumentResult(
                original_filename=candidate.filename,
                status=UploadStatus.IMPORTED,
                final_filename=target_path.name,
                relative_path=f"{self.upload_subdirectory}/{target_path.name}",
            )
        except ValueError as exc:
            return UploadedDocumentResult(
                original_filename=candidate.filename or "(empty filename)",
                status=UploadStatus.REJECTED,
                reason=sanitized_reason(exc),
            )
        except OSError as exc:
            return UploadedDocumentResult(
                original_filename=candidate.filename or "(empty filename)",
                status=UploadStatus.FAILED,
                reason=sanitized_reason(exc) or "Local write failed.",
            )

    def _ensure_upload_directory(self) -> Path:
        try:
            self.upload_directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise OSError("Documents upload directory is unavailable.") from exc
        if not self.upload_directory.is_dir():
            raise OSError("Documents upload destination is not a directory.")
        return self.upload_directory

    def _assert_within_upload_directory(self, path: Path) -> None:
        upload_root = self.upload_directory.resolve()
        resolved = path.resolve()
        if resolved != upload_root and upload_root not in resolved.parents:
            raise ValueError("Resolved upload path is outside the upload directory.")


def sanitize_pdf_filename(filename: str) -> str:
    raw_name = filename.strip()
    if not raw_name:
        raise ValueError("Filename is empty.")
    if raw_name in {".", ".."}:
        raise ValueError("Filename is not allowed.")
    windows_path = PureWindowsPath(raw_name)
    posix_path = PurePosixPath(raw_name)
    if windows_path.is_absolute() or posix_path.is_absolute() or windows_path.drive:
        raise ValueError("Absolute paths are not allowed.")
    parts = raw_name.replace("\\", "/").split("/")
    if any(part == ".." for part in parts):
        raise ValueError("Path traversal is not allowed.")
    final_name = parts[-1].strip()
    if not final_name or final_name in {".", ".."}:
        raise ValueError("Filename is empty.")
    if Path(final_name).suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")
    if final_name.lower().endswith(".pdf.exe"):
        raise ValueError("Only PDF files are supported.")
    return final_name


def validate_pdf_upload(filename: str, content: bytes, max_size_bytes: int) -> None:
    if Path(filename).suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")
    if not content:
        raise ValueError("PDF file is empty.")
    if len(content) > max_size_bytes:
        raise ValueError("PDF file exceeds the upload size limit.")
    if not content.startswith(PDF_SIGNATURE):
        raise ValueError("File does not look like a valid PDF.")


def duplicate_safe_path(directory: Path, filename: str) -> Path:
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    candidate = directory / filename
    counter = 1
    while candidate.exists():
        candidate = directory / f"{stem} ({counter}){suffix}"
        counter += 1
    return candidate


def atomic_write_bytes(target_path: Path, content: bytes) -> None:
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("wb", delete=False, dir=target_path.parent, prefix=f".{target_path.name}.", suffix=".tmp") as temp_file:
            temp_file.write(content)
            temp_file.flush()
            os.fsync(temp_file.fileno())
            temp_path = Path(temp_file.name)
        if target_path.exists():
            raise FileExistsError("Upload destination already exists.")
        try:
            os.link(temp_path, target_path)
        except OSError:
            if target_path.exists():
                raise FileExistsError("Upload destination already exists.")
            temp_path.rename(target_path)
            temp_path = None
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def sanitized_reason(exc: BaseException) -> str:
    message = str(exc).strip().splitlines()[0] if str(exc).strip() else "Upload failed."
    return message
