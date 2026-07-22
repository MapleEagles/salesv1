from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from src.database import connect_database, initialize_database
from src.ingestion.pdf_parser import PDFParser, ParsedPDFDocument


class DocumentCategory(str, Enum):
    SALES_MANUAL = "sales_manual"
    SALES_COURSE = "sales_course"
    PRODUCT = "product"
    TECHNICAL = "technical"
    STANDARD = "standard"
    CASE = "case"
    UNCATEGORIZED = "uncategorized"


class StoredParseStatus(str, Enum):
    UNPARSED = "UNPARSED"
    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    EMPTY = "EMPTY"


CATEGORY_FOLDER_MAP = {
    "01_sales_manuals": DocumentCategory.SALES_MANUAL,
    "02_sales_courses": DocumentCategory.SALES_COURSE,
    "03_products": DocumentCategory.PRODUCT,
    "04_technical": DocumentCategory.TECHNICAL,
    "05_standards": DocumentCategory.STANDARD,
    "06_cases": DocumentCategory.CASE,
}


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    file_name: str
    relative_path: str
    category: DocumentCategory | str
    file_size_bytes: int
    modified_at: str
    file_hash: str
    page_count: int | None
    total_character_count: int | None
    parse_status: str
    discovered_at: str
    last_seen_at: str
    last_parsed_at: str | None
    is_enabled: bool
    notes: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class SynchronizationSummary:
    discovered: int = 0
    added: int = 0
    changed: int = 0
    unchanged: int = 0
    missing: int = 0
    errors: int = 0


class DocumentService:
    def __init__(self, database_path: Path, documents_dir: Path) -> None:
        self.database_path = database_path
        self.documents_dir = documents_dir

    def initialize(self) -> None:
        initialize_database(self.database_path)

    def synchronize(self) -> SynchronizationSummary:
        self.initialize()
        parser = PDFParser(self.documents_dir)
        now = utc_now_iso()
        hash_cache: dict[Path, str] = {}
        discovered = parser.discover_pdfs()
        discovered_paths = {file_info.relative_path for file_info in discovered}
        added = changed = unchanged = errors = 0

        with connect_database(self.database_path) as connection:
            existing = self._records_by_relative_path(connection)

            for file_info in discovered:
                try:
                    modified_at = file_modified_at_iso(file_info.path)
                    current_record = existing.get(file_info.relative_path)
                    category = infer_category(file_info.relative_path).value

                    if current_record is None:
                        file_hash = hash_file(file_info.path, hash_cache)
                        connection.execute(
                            """
                            INSERT INTO documents (
                                id, file_name, relative_path, category, file_size_bytes,
                                modified_at, file_hash, page_count, total_character_count,
                                parse_status, discovered_at, last_seen_at, last_parsed_at,
                                is_enabled, notes, created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                file_info.document_id,
                                file_info.file_name,
                                file_info.relative_path,
                                category,
                                file_info.file_size_bytes,
                                modified_at,
                                file_hash,
                                None,
                                None,
                                StoredParseStatus.UNPARSED.value,
                                now,
                                now,
                                None,
                                1,
                                None,
                                now,
                                now,
                            ),
                        )
                        added += 1
                    elif self._needs_metadata_refresh(current_record, file_info.file_name, file_info.file_size_bytes, modified_at):
                        file_hash = hash_file(file_info.path, hash_cache)
                        connection.execute(
                            """
                            UPDATE documents
                            SET file_name = ?, file_size_bytes = ?, modified_at = ?,
                                file_hash = ?, last_seen_at = ?, is_enabled = 1,
                                updated_at = ?
                            WHERE relative_path = ?
                            """,
                            (
                                file_info.file_name,
                                file_info.file_size_bytes,
                                modified_at,
                                file_hash,
                                now,
                                now,
                                file_info.relative_path,
                            ),
                        )
                        changed += 1
                    else:
                        connection.execute(
                            "UPDATE documents SET last_seen_at = ? WHERE relative_path = ?",
                            (now, file_info.relative_path),
                        )
                        unchanged += 1
                except OSError:
                    errors += 1
                    continue
                except sqlite3.DatabaseError as exc:
                    raise RuntimeError(f"Unable to synchronize PDF metadata for {file_info.relative_path}") from exc

            missing = self._mark_missing_documents(connection, discovered_paths, now)
            connection.commit()

        return SynchronizationSummary(
            discovered=len(discovered),
            added=added,
            changed=changed,
            unchanged=unchanged,
            missing=missing,
            errors=errors,
        )

    def list_documents(
        self,
        category: DocumentCategory | None = None,
        parse_status: str | None = None,
        enabled: bool | None = None,
        filename_keyword: str | None = None,
    ) -> list[DocumentRecord]:
        self.initialize()
        clauses: list[str] = []
        parameters: list[object] = []

        if category is not None:
            clauses.append("category = ?")
            parameters.append(category.value)
        if parse_status:
            clauses.append("parse_status = ?")
            parameters.append(parse_status)
        if enabled is not None:
            clauses.append("is_enabled = ?")
            parameters.append(1 if enabled else 0)
        if filename_keyword:
            clauses.append("file_name LIKE ?")
            parameters.append(f"%{filename_keyword}%")

        query = "SELECT * FROM documents"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY relative_path COLLATE NOCASE"

        with connect_database(self.database_path) as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [record_from_row(row) for row in rows]

    def get_document(self, document_id: str) -> DocumentRecord | None:
        self.initialize()
        with connect_database(self.database_path) as connection:
            row = connection.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        return record_from_row(row) if row else None

    def update_editable_fields(
        self,
        document_id: str,
        category: DocumentCategory | str,
        is_enabled: bool,
        notes: str | None,
    ) -> None:
        self.initialize()
        now = utc_now_iso()
        with connect_database(self.database_path) as connection:
            connection.execute(
                """
                UPDATE documents
                SET category = ?, is_enabled = ?, notes = ?, updated_at = ?
                WHERE id = ?
                """,
                (category_to_value(category), 1 if is_enabled else 0, notes, now, document_id),
            )
            connection.commit()

    def update_parse_metadata(self, parsed_document: ParsedPDFDocument) -> None:
        self.initialize()
        now = utc_now_iso()
        with connect_database(self.database_path) as connection:
            connection.execute(
                """
                UPDATE documents
                SET page_count = ?, total_character_count = ?, parse_status = ?,
                    last_parsed_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    parsed_document.summary.page_count,
                    parsed_document.summary.total_characters,
                    parsed_document.summary.parse_status.value,
                    now,
                    now,
                    parsed_document.summary.document_id,
                ),
            )
            connection.commit()

    def parse_document(self, document: DocumentRecord) -> ParsedPDFDocument:
        parser = PDFParser(self.documents_dir)
        pdf_path = self.documents_dir / Path(document.relative_path)
        parsed_document = parser.parse_pdf(pdf_path)
        self.update_parse_metadata(parsed_document)
        return parsed_document

    def _records_by_relative_path(self, connection: sqlite3.Connection) -> dict[str, sqlite3.Row]:
        rows = connection.execute("SELECT * FROM documents").fetchall()
        return {row["relative_path"]: row for row in rows}

    def _needs_metadata_refresh(
        self,
        current_record: sqlite3.Row,
        file_name: str,
        file_size_bytes: int,
        modified_at: str,
    ) -> bool:
        return (
            current_record["file_size_bytes"] != file_size_bytes
            or current_record["modified_at"] != modified_at
            or current_record["file_name"] != file_name
            or current_record["is_enabled"] == 0
        )

    def _mark_missing_documents(
        self,
        connection: sqlite3.Connection,
        discovered_paths: set[str],
        now: str,
    ) -> int:
        rows = connection.execute(
            "SELECT relative_path FROM documents WHERE is_enabled = 1"
        ).fetchall()
        missing_paths = [row["relative_path"] for row in rows if row["relative_path"] not in discovered_paths]

        for relative_path in missing_paths:
            connection.execute(
                "UPDATE documents SET is_enabled = 0, updated_at = ? WHERE relative_path = ?",
                (now, relative_path),
            )

        return len(missing_paths)


def record_from_row(row: sqlite3.Row) -> DocumentRecord:
    return DocumentRecord(
        id=row["id"],
        file_name=row["file_name"],
        relative_path=row["relative_path"],
        category=parse_category(row["category"]),
        file_size_bytes=row["file_size_bytes"],
        modified_at=row["modified_at"],
        file_hash=row["file_hash"],
        page_count=row["page_count"],
        total_character_count=row["total_character_count"],
        parse_status=row["parse_status"],
        discovered_at=row["discovered_at"],
        last_seen_at=row["last_seen_at"],
        last_parsed_at=row["last_parsed_at"],
        is_enabled=bool(row["is_enabled"]),
        notes=row["notes"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def infer_category(relative_path: str) -> DocumentCategory:
    parts = Path(relative_path).as_posix().split("/")
    if len(parts) < 2:
        return DocumentCategory.UNCATEGORIZED
    return CATEGORY_FOLDER_MAP.get(parts[0], DocumentCategory.UNCATEGORIZED)


def parse_category(value: str) -> DocumentCategory | str:
    try:
        return DocumentCategory(value)
    except ValueError:
        return value


def category_to_value(category: DocumentCategory | str) -> str:
    return category.value if isinstance(category, DocumentCategory) else category


def hash_file(file_path: Path, cache: dict[Path, str] | None = None) -> str:
    resolved_path = file_path.resolve()
    if cache is not None and resolved_path in cache:
        return cache[resolved_path]

    digest = hashlib.sha256()
    with file_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    file_hash = digest.hexdigest()
    if cache is not None:
        cache[resolved_path] = file_hash
    return file_hash


def file_modified_at_iso(file_path: Path) -> str:
    modified_at = datetime.fromtimestamp(file_path.stat().st_mtime, tz=timezone.utc)
    return modified_at.isoformat()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
