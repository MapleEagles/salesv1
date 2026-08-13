from __future__ import annotations

import logging
import sqlite3
from dataclasses import replace
from pathlib import Path

from src.chunking.chunk_builder import ChunkBuilder
from src.chunking.models import (
    ChunkBuildResult,
    ChunkQualityStatus,
    ChunkType,
    KnowledgeChunk,
    content_hash,
    encode_flags,
    stable_chunk_id,
    decode_flags,
)
from src.chunking.validator import estimate_tokens, validate_chunk
from src.database import connect_database, initialize_database
from src.ingestion.pdf_parser import ParsedPDFDocument
from src.services.document_service import utc_now_iso
from src.services.structure_service import StructureService

logger = logging.getLogger(__name__)


class ChunkService:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def initialize(self) -> None:
        initialize_database(self.database_path)

    def build_chunks_for_document(
        self,
        parsed_document: ParsedPDFDocument,
        overwrite_manual: bool = False,
    ) -> ChunkBuildResult:
        self.initialize()
        structure_service = StructureService(self.database_path)
        sections = structure_service.list_sections(parsed_document.summary.document_id)
        logger.info(
            "Chunk generation input: document_id=%s parser_characters=%s sections=%s",
            parsed_document.summary.document_id,
            parsed_document.summary.total_characters,
            len(sections),
        )
        builder = ChunkBuilder()
        result = builder.build(parsed_document, sections)
        inserted = self.replace_automatic_chunks(parsed_document.summary.document_id, result.chunks, overwrite_manual)
        logger.info(
            "Chunk generation complete: document_id=%s candidate_final_chunks=%s sqlite_inserted_chunks=%s warnings=%s invalid_chunks=%s",
            parsed_document.summary.document_id,
            result.total_chunks,
            inserted,
            len(result.warnings),
            result.invalid_chunks,
        )
        return result

    def replace_automatic_chunks(
        self,
        document_id: str,
        chunks: tuple[KnowledgeChunk, ...],
        overwrite_manual: bool = False,
    ) -> int:
        self.initialize()
        now = utc_now_iso()
        inserted_count = 0
        with connect_database(self.database_path) as connection:
            try:
                connection.execute("BEGIN")
                if overwrite_manual:
                    connection.execute("DELETE FROM knowledge_chunks WHERE document_id = ?", (document_id,))
                else:
                    connection.execute("DELETE FROM knowledge_chunks WHERE document_id = ? AND is_manual = 0", (document_id,))
                occupied_orders = self._manual_chunk_orders(connection, document_id) if not overwrite_manual else set()
                for chunk in chunks:
                    insert_chunk = self._avoid_manual_order_collision(chunk, occupied_orders)
                    occupied_orders.add((insert_chunk.section_id, insert_chunk.chunk_order))
                    self._insert_chunk(connection, insert_chunk, now)
                    inserted_count += 1
                connection.commit()
            except sqlite3.DatabaseError:
                connection.rollback()
                raise
        logger.info(
            "SQLite inserted chunk count: document_id=%s inserted=%s overwrite_manual=%s",
            document_id,
            inserted_count,
            overwrite_manual,
        )
        return inserted_count

    def list_chunks(
        self,
        document_id: str,
        section_id: str | None = None,
        chunk_type: str | None = None,
        quality_status: str | None = None,
        keyword: str | None = None,
    ) -> list[KnowledgeChunk]:
        self.initialize()
        clauses = ["document_id = ?"]
        parameters: list[object] = [document_id]
        if section_id:
            clauses.append("section_id = ?")
            parameters.append(section_id)
        if chunk_type:
            clauses.append("chunk_type = ?")
            parameters.append(chunk_type)
        if quality_status:
            clauses.append("quality_status = ?")
            parameters.append(quality_status)
        if keyword:
            clauses.append("content LIKE ?")
            parameters.append(f"%{keyword}%")
        query = "SELECT * FROM knowledge_chunks WHERE " + " AND ".join(clauses) + " ORDER BY chunk_order"
        with connect_database(self.database_path) as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [chunk_from_row(row) for row in rows]

    def list_chunks_by_section(self, section_id: str) -> list[KnowledgeChunk]:
        self.initialize()
        with connect_database(self.database_path) as connection:
            rows = connection.execute(
                "SELECT * FROM knowledge_chunks WHERE section_id = ? ORDER BY chunk_order",
                (section_id,),
            ).fetchall()
        return [chunk_from_row(row) for row in rows]

    def delete_automatic_chunks_for_document(self, document_id: str) -> None:
        self.initialize()
        with connect_database(self.database_path) as connection:
            connection.execute("DELETE FROM knowledge_chunks WHERE document_id = ? AND is_manual = 0", (document_id,))
            connection.commit()

    def add_manual_chunk(
        self,
        document_id: str,
        section_id: str,
        title: str | None,
        content: str,
        start_page: int,
        end_page: int,
    ) -> KnowledgeChunk:
        next_order = self._next_chunk_order(section_id)
        chunk = make_manual_chunk(document_id, section_id, next_order, title, content, start_page, end_page)
        if chunk.quality_status == ChunkQualityStatus.INVALID:
            raise ValueError(f"Invalid manual chunk: {', '.join(chunk.quality_flags)}")
        now = utc_now_iso()
        with connect_database(self.database_path) as connection:
            self._insert_chunk(connection, chunk, now)
            connection.commit()
        return chunk

    def update_manual_chunk(
        self,
        chunk_id: str,
        title: str | None,
        content: str,
        start_page: int,
        end_page: int,
    ) -> KnowledgeChunk:
        existing = self.get_chunk(chunk_id)
        if existing is None:
            raise ValueError(f"Chunk does not exist: {chunk_id}")
        updated = make_manual_chunk(existing.document_id, existing.section_id, existing.chunk_order, title, content, start_page, end_page)
        if updated.quality_status == ChunkQualityStatus.INVALID:
            raise ValueError(f"Invalid manual chunk: {', '.join(updated.quality_flags)}")
        now = utc_now_iso()
        with connect_database(self.database_path) as connection:
            connection.execute(
                """
                UPDATE knowledge_chunks
                SET id = ?, title = ?, content = ?, start_page = ?, end_page = ?,
                    character_count = ?, token_estimate = ?, content_hash = ?,
                    quality_status = ?, quality_flags = ?, is_manual = 1,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    updated.id,
                    updated.title,
                    updated.content,
                    updated.start_page,
                    updated.end_page,
                    updated.character_count,
                    updated.token_estimate,
                    updated.content_hash,
                    updated.quality_status.value,
                    encode_flags(updated.quality_flags),
                    now,
                    chunk_id,
                ),
            )
            connection.commit()
        return updated

    def delete_manual_chunk(self, chunk_id: str) -> None:
        with connect_database(self.database_path) as connection:
            connection.execute("DELETE FROM knowledge_chunks WHERE id = ? AND is_manual = 1", (chunk_id,))
            connection.commit()

    def get_chunk(self, chunk_id: str) -> KnowledgeChunk | None:
        self.initialize()
        with connect_database(self.database_path) as connection:
            row = connection.execute("SELECT * FROM knowledge_chunks WHERE id = ?", (chunk_id,)).fetchone()
        return chunk_from_row(row) if row else None

    def _next_chunk_order(self, section_id: str) -> int:
        with connect_database(self.database_path) as connection:
            row = connection.execute(
                "SELECT COALESCE(MAX(chunk_order), -1) + 1 AS next_order FROM knowledge_chunks WHERE section_id = ?",
                (section_id,),
            ).fetchone()
        return int(row["next_order"])

    def _insert_chunk(self, connection: sqlite3.Connection, chunk: KnowledgeChunk, now: str) -> None:
        connection.execute(
            """
            INSERT OR REPLACE INTO knowledge_chunks (
                id, document_id, section_id, chunk_order, chunk_type, title,
                content, start_page, end_page, character_count, token_estimate,
                content_hash, quality_status, quality_flags, is_manual,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chunk.id,
                chunk.document_id,
                chunk.section_id,
                chunk.chunk_order,
                chunk.chunk_type.value,
                chunk.title,
                chunk.content,
                chunk.start_page,
                chunk.end_page,
                chunk.character_count,
                chunk.token_estimate,
                chunk.content_hash,
                chunk.quality_status.value,
                encode_flags(chunk.quality_flags),
                1 if chunk.is_manual else 0,
                now,
                now,
            ),
        )

    def _manual_chunk_orders(self, connection: sqlite3.Connection, document_id: str) -> set[tuple[str, int]]:
        rows = connection.execute(
            "SELECT section_id, chunk_order FROM knowledge_chunks WHERE document_id = ? AND is_manual = 1",
            (document_id,),
        ).fetchall()
        return {(row["section_id"], row["chunk_order"]) for row in rows}

    def _avoid_manual_order_collision(
        self,
        chunk: KnowledgeChunk,
        occupied_orders: set[tuple[str, int]],
    ) -> KnowledgeChunk:
        order = chunk.chunk_order
        while (chunk.section_id, order) in occupied_orders:
            order += 1
        if order == chunk.chunk_order:
            return chunk
        return replace(chunk, chunk_order=order, id=stable_chunk_id(chunk.document_id, chunk.section_id, order, chunk.content_hash))


def make_manual_chunk(
    document_id: str,
    section_id: str,
    chunk_order: int,
    title: str | None,
    content: str,
    start_page: int,
    end_page: int,
) -> KnowledgeChunk:
    digest = content_hash(content)
    token_estimate = estimate_tokens(content)
    from src.chunking.models import ChunkingConfig

    quality = validate_chunk(content, start_page, end_page, ChunkingConfig())
    return KnowledgeChunk(
        id=stable_chunk_id(document_id, section_id, chunk_order, digest),
        document_id=document_id,
        section_id=section_id,
        chunk_order=chunk_order,
        chunk_type=ChunkType.SECTION,
        title=title,
        content=content,
        start_page=start_page,
        end_page=end_page,
        character_count=len(content),
        token_estimate=token_estimate,
        content_hash=digest,
        quality_status=quality.quality_status,
        quality_flags=quality.flags,
        is_manual=True,
    )


def chunk_from_row(row: sqlite3.Row) -> KnowledgeChunk:
    return KnowledgeChunk(
        id=row["id"],
        document_id=row["document_id"],
        section_id=row["section_id"],
        chunk_order=row["chunk_order"],
        chunk_type=ChunkType(row["chunk_type"]),
        title=row["title"],
        content=row["content"],
        start_page=row["start_page"],
        end_page=row["end_page"],
        character_count=row["character_count"],
        token_estimate=row["token_estimate"],
        content_hash=row["content_hash"],
        quality_status=ChunkQualityStatus(row["quality_status"]),
        quality_flags=decode_flags(row["quality_flags"]),
        is_manual=bool(row["is_manual"]),
    )
