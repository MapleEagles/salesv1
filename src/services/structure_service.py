from __future__ import annotations

import logging
import sqlite3
from dataclasses import replace
from pathlib import Path

from src.database import connect_database, initialize_database
from src.ingestion.pdf_parser import ParsedPDFDocument
from src.services.document_service import DocumentRecord, utc_now_iso
from src.structure.heading_detector import detect_headings
from src.structure.models import (
    DocumentSection,
    DocumentStructure,
    SectionSourceType,
    StructureStatus,
    normalize_title,
    stable_section_id,
)
from src.structure.section_builder import build_section_tree, evaluate_candidates, prefer_toc_and_heading_candidates
from src.structure.toc_detector import detect_toc_entries

logger = logging.getLogger(__name__)


class StructureService:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def initialize(self) -> None:
        initialize_database(self.database_path)

    def detect_structure(
        self,
        document: DocumentRecord,
        parsed_document: ParsedPDFDocument,
        overwrite_manual: bool = False,
    ) -> DocumentStructure:
        self.initialize()
        toc_result = detect_toc_entries(parsed_document.pages)
        toc_titles = {normalize_title(candidate.title) for candidate in toc_result.candidates}
        heading_result = detect_headings(parsed_document.pages, toc_titles=toc_titles)
        candidates = prefer_toc_and_heading_candidates(toc_result.candidates, heading_result.candidates)
        _, diagnostics = evaluate_candidates(candidates, reliable_toc_titles=toc_titles)
        sections = build_section_tree(
            document.id,
            candidates,
            max(1, parsed_document.summary.page_count),
            reliable_toc_titles=toc_titles,
        )
        if not sections and parsed_document.summary.total_characters > 0 and parsed_document.summary.page_count > 0:
            sections = (
                inferred_full_document_section(
                    document.id,
                    parsed_document.summary.file_name,
                    parsed_document.summary.page_count,
                ),
            )
            logger.info(
                "Structure fallback section created: document_id=%s pages=%s characters=%s",
                document.id,
                parsed_document.summary.page_count,
                parsed_document.summary.total_characters,
            )
        status = StructureStatus.SUCCESS if sections else StructureStatus.EMPTY
        warnings = tuple(toc_result.warnings + heading_result.warnings)
        if len(sections) == 1 and sections[0].source_type == SectionSourceType.INFERRED:
            warnings = warnings + ("No reliable document structure was detected; using full-document fallback section.",)
        elif not sections and parsed_document.summary.page_count:
            warnings = warnings + ("No reliable document structure was detected.",)

        structure = DocumentStructure(
            document_id=document.id,
            sections=sections,
            detected_toc_pages=toc_result.detected_toc_pages,
            warnings=warnings,
            status=status,
            diagnostics=diagnostics,
        )
        self.replace_detected_sections(structure, overwrite_manual=overwrite_manual)
        return structure

    def list_sections(self, document_id: str) -> list[DocumentSection]:
        self.initialize()
        with connect_database(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT * FROM document_sections
                WHERE document_id = ?
                ORDER BY start_page, level, order_index
                """,
                (document_id,),
            ).fetchall()
        return [section_from_row(row) for row in rows]

    def get_section(self, section_id: str) -> DocumentSection | None:
        self.initialize()
        with connect_database(self.database_path) as connection:
            row = connection.execute("SELECT * FROM document_sections WHERE id = ?", (section_id,)).fetchone()
        return section_from_row(row) if row else None

    def replace_detected_sections(self, structure: DocumentStructure, overwrite_manual: bool = False) -> None:
        self.initialize()
        now = utc_now_iso()
        with connect_database(self.database_path) as connection:
            try:
                connection.execute("BEGIN")
                if overwrite_manual:
                    connection.execute("DELETE FROM document_sections WHERE document_id = ?", (structure.document_id,))
                else:
                    connection.execute(
                        "DELETE FROM document_sections WHERE document_id = ? AND is_manual = 0",
                        (structure.document_id,),
                    )
                for section in structure.sections:
                    connection.execute(
                        """
                        INSERT OR REPLACE INTO document_sections (
                            id, document_id, parent_section_id, title, normalized_title,
                            level, order_index, start_page, end_page, source_type,
                            confidence, is_manual, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            section.id,
                            section.document_id,
                            section.parent_section_id,
                            section.title,
                            section.normalized_title,
                            section.level,
                            section.order_index,
                            section.start_page,
                            section.end_page,
                            section.source_type.value,
                            section.confidence,
                            1 if section.is_manual else 0,
                            now,
                            now,
                        ),
                    )
                connection.commit()
            except sqlite3.DatabaseError:
                connection.rollback()
                raise

    def add_manual_section(
        self,
        document_id: str,
        title: str,
        level: int,
        start_page: int,
        end_page: int,
        parent_section_id: str | None,
    ) -> DocumentSection:
        self.initialize()
        section = DocumentSection(
            id=stable_section_id(document_id, level, f"manual:{title}", start_page),
            document_id=document_id,
            parent_section_id=parent_section_id or None,
            title=title.strip(),
            normalized_title=normalize_title(title),
            level=level,
            order_index=self._next_order_index(document_id),
            start_page=start_page,
            end_page=end_page,
            source_type=SectionSourceType.MANUAL,
            confidence=1.0,
            is_manual=True,
        )
        self._validate_section(section)
        self._insert_section(section)
        return section

    def update_manual_section(
        self,
        section_id: str,
        title: str,
        level: int,
        start_page: int,
        end_page: int,
        parent_section_id: str | None,
    ) -> DocumentSection:
        self.initialize()
        existing = self.get_section(section_id)
        if existing is None:
            raise ValueError(f"Section does not exist: {section_id}")
        updated = replace(
            existing,
            title=title.strip(),
            normalized_title=normalize_title(title),
            level=level,
            start_page=start_page,
            end_page=end_page,
            parent_section_id=parent_section_id or None,
            source_type=SectionSourceType.MANUAL,
            confidence=1.0,
            is_manual=True,
        )
        self._validate_section(updated)
        if updated.parent_section_id and self._would_create_cycle(updated.id, updated.parent_section_id):
            raise ValueError("Circular parent relationship is not allowed.")

        now = utc_now_iso()
        with connect_database(self.database_path) as connection:
            connection.execute(
                """
                UPDATE document_sections
                SET parent_section_id = ?, title = ?, normalized_title = ?, level = ?,
                    start_page = ?, end_page = ?, source_type = ?, confidence = ?,
                    is_manual = 1, updated_at = ?
                WHERE id = ?
                """,
                (
                    updated.parent_section_id,
                    updated.title,
                    updated.normalized_title,
                    updated.level,
                    updated.start_page,
                    updated.end_page,
                    updated.source_type.value,
                    updated.confidence,
                    now,
                    updated.id,
                ),
            )
            connection.commit()
        return updated

    def delete_section(self, section_id: str) -> None:
        self.initialize()
        with connect_database(self.database_path) as connection:
            connection.execute("DELETE FROM document_sections WHERE id = ?", (section_id,))
            connection.execute(
                "UPDATE document_sections SET parent_section_id = NULL WHERE parent_section_id = ?",
                (section_id,),
            )
            connection.commit()

    def _insert_section(self, section: DocumentSection) -> None:
        now = utc_now_iso()
        with connect_database(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO document_sections (
                    id, document_id, parent_section_id, title, normalized_title,
                    level, order_index, start_page, end_page, source_type,
                    confidence, is_manual, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    section.id,
                    section.document_id,
                    section.parent_section_id,
                    section.title,
                    section.normalized_title,
                    section.level,
                    section.order_index,
                    section.start_page,
                    section.end_page,
                    section.source_type.value,
                    section.confidence,
                    1,
                    now,
                    now,
                ),
            )
            connection.commit()

    def _next_order_index(self, document_id: str) -> int:
        with connect_database(self.database_path) as connection:
            row = connection.execute(
                "SELECT COALESCE(MAX(order_index), -1) + 1 AS next_index FROM document_sections WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return int(row["next_index"])

    def _validate_section(self, section: DocumentSection) -> None:
        if not section.title.strip():
            raise ValueError("Section title is required.")
        if section.level < 1 or section.level > 3:
            raise ValueError("Section level must be between 1 and 3.")
        if section.start_page < 1 or section.end_page < section.start_page:
            raise ValueError("Section page range is invalid.")
        if section.parent_section_id:
            parent = self.get_section(section.parent_section_id)
            if parent is None:
                raise ValueError("Parent section does not exist.")
            if parent.document_id != section.document_id:
                raise ValueError("Parent section belongs to a different document.")
            if not (parent.start_page <= section.start_page <= section.end_page <= parent.end_page):
                raise ValueError("Child page range must fit inside the parent page range.")

    def _would_create_cycle(self, section_id: str, parent_section_id: str) -> bool:
        current_parent = parent_section_id
        seen: set[str] = {section_id}
        while current_parent:
            if current_parent in seen:
                return True
            seen.add(current_parent)
            parent = self.get_section(current_parent)
            current_parent = parent.parent_section_id if parent else None
        return False


def section_from_row(row: sqlite3.Row) -> DocumentSection:
    return DocumentSection(
        id=row["id"],
        document_id=row["document_id"],
        parent_section_id=row["parent_section_id"],
        title=row["title"],
        normalized_title=row["normalized_title"],
        level=row["level"],
        order_index=row["order_index"],
        start_page=row["start_page"],
        end_page=row["end_page"],
        source_type=SectionSourceType(row["source_type"]),
        confidence=row["confidence"],
        is_manual=bool(row["is_manual"]),
    )


def inferred_full_document_section(document_id: str, file_name: str, page_count: int) -> DocumentSection:
    title = Path(file_name).stem or "Full Document"
    return DocumentSection(
        id=stable_section_id(document_id, 1, f"inferred:{title}", 1),
        document_id=document_id,
        parent_section_id=None,
        title=title,
        normalized_title=normalize_title(title),
        level=1,
        order_index=0,
        start_page=1,
        end_page=max(1, page_count),
        source_type=SectionSourceType.INFERRED,
        confidence=0.5,
        is_manual=False,
    )
