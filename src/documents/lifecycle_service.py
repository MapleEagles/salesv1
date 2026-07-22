from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath, PureWindowsPath

from src.database import connect_database
from src.services.document_service import DocumentRecord, DocumentService, category_to_value


UPLOADED_SUBDIRECTORY = "uploaded"


class LifecycleOperationStatus(str, Enum):
    SUCCESS = "Success"
    REJECTED = "Rejected"
    FAILED = "Failed"
    UNCHANGED = "Unchanged"


@dataclass(frozen=True)
class DocumentLifecycleResult:
    success: bool
    action: str
    document_id: str
    status: LifecycleOperationStatus
    message: str
    synchronization_occurred: bool = False
    index_marked_stale: bool = False


@dataclass(frozen=True)
class DeleteDocumentResult(DocumentLifecycleResult):
    pass


class DocumentLifecycleService:
    def __init__(self, document_service: DocumentService) -> None:
        self.document_service = document_service

    @property
    def documents_root(self) -> Path:
        return self.document_service.documents_dir

    @property
    def uploaded_root(self) -> Path:
        return self.documents_root / UPLOADED_SUBDIRECTORY

    def can_delete_document(self, document: DocumentRecord) -> bool:
        try:
            self.resolve_deletable_document_path(document)
        except (FileNotFoundError, ValueError, OSError):
            return False
        return True

    def resolve_deletable_document_path(self, document: DocumentRecord) -> Path:
        relative_path = document.relative_path.strip()
        if not relative_path:
            raise ValueError("Document path is missing.")
        windows_path = PureWindowsPath(relative_path)
        posix_path = PurePosixPath(relative_path)
        if windows_path.is_absolute() or posix_path.is_absolute() or windows_path.drive:
            raise ValueError("Document path is not eligible for deletion.")
        parts = relative_path.replace("\\", "/").split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise ValueError("Document path is not eligible for deletion.")
        if parts[0] != UPLOADED_SUBDIRECTORY:
            raise ValueError("Only documents imported through the upload interface can be deleted here.")
        if Path(parts[-1]).suffix.lower() != ".pdf":
            raise ValueError("Only uploaded PDF files can be deleted here.")

        documents_root = self.documents_root.resolve()
        uploaded_root = self.uploaded_root.resolve()
        target = (documents_root / Path(*parts)).resolve()
        if target == uploaded_root or uploaded_root not in target.parents:
            raise ValueError("Document path is not eligible for deletion.")
        if not target.exists():
            raise FileNotFoundError("Uploaded PDF file is already missing.")
        if not target.is_file():
            raise ValueError("Only uploaded PDF files can be deleted here.")
        return target

    def delete_uploaded_document(self, document: DocumentRecord) -> DeleteDocumentResult:
        try:
            target = self.resolve_deletable_document_path(document)
            target.unlink()
            return DeleteDocumentResult(
                success=True,
                action="delete",
                document_id=document.id,
                status=LifecycleOperationStatus.SUCCESS,
                message="Uploaded PDF deleted.",
                index_marked_stale=True,
            )
        except FileNotFoundError as exc:
            return DeleteDocumentResult(False, "delete", document.id, LifecycleOperationStatus.FAILED, sanitized_lifecycle_message(exc))
        except (ValueError, OSError) as exc:
            return DeleteDocumentResult(False, "delete", document.id, LifecycleOperationStatus.REJECTED, sanitized_lifecycle_message(exc))

    def update_document_enabled(self, document: DocumentRecord, enabled: bool) -> DocumentLifecycleResult:
        if document.is_enabled == enabled:
            return DocumentLifecycleResult(
                success=True,
                action="enable" if enabled else "disable",
                document_id=document.id,
                status=LifecycleOperationStatus.UNCHANGED,
                message="Document enabled state is already set.",
                index_marked_stale=False,
            )
        try:
            self.document_service.update_editable_fields(document.id, document.category, enabled, document.notes)
        except sqlite3.DatabaseError as exc:
            return DocumentLifecycleResult(False, "enable" if enabled else "disable", document.id, LifecycleOperationStatus.FAILED, sanitized_lifecycle_message(exc))
        return DocumentLifecycleResult(
            success=True,
            action="enable" if enabled else "disable",
            document_id=document.id,
            status=LifecycleOperationStatus.SUCCESS,
            message="Document enabled state updated.",
            index_marked_stale=True,
        )

    def update_document_category(self, document: DocumentRecord, category: str) -> DocumentLifecycleResult:
        cleaned_category = category.strip()
        if not cleaned_category:
            return DocumentLifecycleResult(False, "category", document.id, LifecycleOperationStatus.REJECTED, "Category must not be blank.")
        if category_to_value(document.category) == cleaned_category:
            return DocumentLifecycleResult(
                success=True,
                action="category",
                document_id=document.id,
                status=LifecycleOperationStatus.UNCHANGED,
                message="Document category is already set.",
                index_marked_stale=False,
            )
        try:
            self.document_service.update_editable_fields(document.id, cleaned_category, document.is_enabled, document.notes)
        except sqlite3.DatabaseError as exc:
            return DocumentLifecycleResult(False, "category", document.id, LifecycleOperationStatus.FAILED, sanitized_lifecycle_message(exc))
        return DocumentLifecycleResult(
            success=True,
            action="category",
            document_id=document.id,
            status=LifecycleOperationStatus.SUCCESS,
            message="Document category updated.",
            index_marked_stale=True,
        )


def sanitized_lifecycle_message(exc: BaseException) -> str:
    message = str(exc).strip().splitlines()[0] if str(exc).strip() else "Document lifecycle operation failed."
    return message
