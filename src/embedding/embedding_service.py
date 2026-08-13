from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Callable

from src.database import connect_database, initialize_database
from src.embedding.config import EmbeddingConfig, get_embedding_config
from src.embedding.embedding_provider import EmbeddingProvider
from src.embedding.models import (
    ChunkEmbedding,
    DocumentEmbeddingStatus,
    EmbeddingBuildSummary,
    EmbeddingPreview,
    EmbeddingStatus,
    encode_embedding,
    stable_embedding_id,
)
from src.services.document_service import utc_now_iso


ProgressCallback = Callable[[int, int], None]
logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(
        self,
        database_path: Path,
        provider: EmbeddingProvider | None = None,
        config: EmbeddingConfig | None = None,
    ) -> None:
        self.database_path = database_path
        self.config = config or get_embedding_config()
        if provider is None:
            self.provider = self._provider_from_config()
        else:
            self.provider = provider

    def initialize(self) -> None:
        initialize_database(self.database_path)

    def _provider_from_config(self) -> EmbeddingProvider:
        provider_name = self.config.provider.strip().lower()
        if provider_name == "openai":
            from src.embedding.openai_provider import OpenAIEmbeddingProvider

            return OpenAIEmbeddingProvider(self.config)
        if provider_name == "ollama":
            from src.embedding.ollama_provider import OllamaEmbeddingProvider

            return OllamaEmbeddingProvider(self.config)
        raise RuntimeError("Unsupported embedding provider. Use 'openai' or 'ollama'.")

    def generate_for_document(
        self,
        document_id: str,
        include_stale: bool = True,
        progress_callback: ProgressCallback | None = None,
    ) -> EmbeddingBuildSummary:
        self.initialize()
        chunks = self._chunks_for_document(document_id)
        statuses = self._status_by_chunk_id(chunks)
        targets = [chunk for chunk in chunks if statuses[chunk["id"]] == EmbeddingStatus.MISSING]
        if include_stale:
            targets.extend(chunk for chunk in chunks if statuses[chunk["id"]] == EmbeddingStatus.STALE)
        skipped_valid = sum(1 for chunk in chunks if statuses[chunk["id"]] == EmbeddingStatus.VALID)
        logger.info(
            "Embedding request count: document_id=%s total_chunks=%s requested=%s skipped_valid=%s provider=%s model=%s",
            document_id,
            len(chunks),
            len(targets),
            skipped_valid,
            self.provider.provider_name(),
            self.provider.model_name(),
        )
        embedded = self._embed_chunks(targets, progress_callback)
        return EmbeddingBuildSummary(
            self.provider.provider_name(),
            self.provider.model_name(),
            len(targets),
            embedded,
            skipped_valid,
            len(targets) - embedded,
        )

    def generate_for_all_documents(self, progress_callback: ProgressCallback | None = None) -> EmbeddingBuildSummary:
        self.initialize()
        document_ids = self._document_ids_with_chunks()
        total = EmbeddingBuildSummary(self.provider.provider_name(), self.provider.model_name(), 0, 0, 0, 0)
        for document_id in document_ids:
            summary = self.generate_for_document(document_id, include_stale=True, progress_callback=progress_callback)
            total = EmbeddingBuildSummary(
                total.provider,
                total.model_name,
                total.requested_chunks + summary.requested_chunks,
                total.embedded_chunks + summary.embedded_chunks,
                total.skipped_valid + summary.skipped_valid,
                total.failed_chunks + summary.failed_chunks,
            )
        return total

    def regenerate_stale_for_document(
        self,
        document_id: str,
        progress_callback: ProgressCallback | None = None,
    ) -> EmbeddingBuildSummary:
        all_chunks = self._chunks_for_document(document_id)
        statuses = self._status_by_chunk_id(all_chunks)
        chunks = [chunk for chunk in all_chunks if statuses[chunk["id"]] == EmbeddingStatus.STALE]
        embedded = self._embed_chunks(chunks, progress_callback)
        return EmbeddingBuildSummary(
            self.provider.provider_name(),
            self.provider.model_name(),
            len(chunks),
            embedded,
            0,
            len(chunks) - embedded,
        )

    def embedding_status_for_chunk(self, chunk: sqlite3.Row) -> EmbeddingStatus:
        with connect_database(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT content_hash, embedding_dimension FROM chunk_embeddings
                WHERE chunk_id = ? AND provider = ? AND model_name = ?
                """,
                (chunk["id"], self.provider.provider_name(), self.provider.model_name()),
            ).fetchone()
        if row is None:
            return EmbeddingStatus.MISSING
        expected_dimension = self.provider.dimension()
        if expected_dimension and int(row["embedding_dimension"] or 0) != expected_dimension:
            return EmbeddingStatus.STALE
        if row["content_hash"] != chunk["content_hash"]:
            return EmbeddingStatus.STALE
        return EmbeddingStatus.VALID

    def list_document_statuses(self) -> list[DocumentEmbeddingStatus]:
        self.initialize()
        with connect_database(self.database_path) as connection:
            documents = connection.execute(
                """
                SELECT d.id, d.file_name, COUNT(k.id) AS chunk_count
                FROM documents d
                JOIN knowledge_chunks k ON k.document_id = d.id
                GROUP BY d.id, d.file_name
                ORDER BY d.file_name COLLATE NOCASE
                """
            ).fetchall()
            statuses: list[DocumentEmbeddingStatus] = []
            embedding_rows = self._embedding_rows_by_chunk_id(connection)
            for document in documents:
                chunks = connection.execute("SELECT * FROM knowledge_chunks WHERE document_id = ?", (document["id"],)).fetchall()
                embedded = missing = stale = 0
                for chunk in chunks:
                    status = self._status_from_embedding_row(chunk, embedding_rows.get(chunk["id"]))
                    if status == EmbeddingStatus.VALID:
                        embedded += 1
                    elif status == EmbeddingStatus.STALE:
                        stale += 1
                    else:
                        missing += 1
                statuses.append(DocumentEmbeddingStatus(document["id"], document["file_name"], document["chunk_count"], embedded, missing, stale))
        return statuses

    def list_embedding_previews(self, document_id: str) -> list[EmbeddingPreview]:
        self.initialize()
        with connect_database(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT k.id AS chunk_id, k.title AS chunk_title, k.start_page, k.end_page,
                       k.content_hash AS chunk_hash, s.title AS section_title,
                       e.provider, e.model_name, e.embedding_dimension, e.content_hash AS embedding_hash,
                       e.created_at
                FROM knowledge_chunks k
                LEFT JOIN document_sections s ON s.id = k.section_id
                LEFT JOIN chunk_embeddings e
                  ON e.chunk_id = k.id AND e.provider = ? AND e.model_name = ?
                WHERE k.document_id = ?
                ORDER BY k.chunk_order
                """,
                (self.provider.provider_name(), self.provider.model_name(), document_id),
            ).fetchall()
        previews: list[EmbeddingPreview] = []
        for row in rows:
            if row["provider"] is None:
                status = EmbeddingStatus.MISSING
            elif self.provider.dimension() and int(row["embedding_dimension"] or 0) != self.provider.dimension():
                status = EmbeddingStatus.STALE
            elif row["embedding_hash"] != row["chunk_hash"]:
                status = EmbeddingStatus.STALE
            else:
                status = EmbeddingStatus.VALID
            previews.append(
                EmbeddingPreview(
                    chunk_id=row["chunk_id"],
                    chunk_title=row["chunk_title"],
                    section_title=row["section_title"],
                    page_range=f"{row['start_page']}-{row['end_page']}",
                    content_hash=row["chunk_hash"],
                    status=status,
                    provider=row["provider"],
                    model_name=row["model_name"],
                    dimension=row["embedding_dimension"],
                    created_at=row["created_at"],
                )
            )
        return previews

    def _embed_chunks(self, chunks: list[sqlite3.Row], progress_callback: ProgressCallback | None = None) -> int:
        embedded = 0
        total = len(chunks)
        for start in range(0, total, self.config.batch_size):
            batch = chunks[start : start + self.config.batch_size]
            vectors = self.provider.embed_batch([chunk["content"] for chunk in batch])
            if len(vectors) != len(batch):
                raise RuntimeError("Embedding provider returned the wrong number of vectors.")
            expected_dimension = self.provider.dimension()
            if expected_dimension and any(len(vector) != expected_dimension for vector in vectors):
                raise RuntimeError("Embedding provider returned a vector with an unexpected dimension.")
            with connect_database(self.database_path) as connection:
                now = utc_now_iso()
                for chunk, vector in zip(batch, vectors):
                    embedding = ChunkEmbedding(
                        id=stable_embedding_id(chunk["id"], self.provider.provider_name(), self.provider.model_name(), chunk["content_hash"]),
                        chunk_id=chunk["id"],
                        provider=self.provider.provider_name(),
                        model_name=self.provider.model_name(),
                        embedding_dimension=len(vector),
                        embedding=vector,
                        content_hash=chunk["content_hash"],
                    )
                    self._upsert_embedding(connection, embedding, now)
                    embedded += 1
                connection.commit()
            if progress_callback:
                progress_callback(min(start + len(batch), total), total)
        return embedded

    def _upsert_embedding(self, connection: sqlite3.Connection, embedding: ChunkEmbedding, now: str) -> None:
        connection.execute(
            """
            INSERT INTO chunk_embeddings (
                id, chunk_id, provider, model_name, embedding_dimension,
                embedding_blob, content_hash, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(chunk_id, provider, model_name)
            DO UPDATE SET
                id = excluded.id,
                embedding_dimension = excluded.embedding_dimension,
                embedding_blob = excluded.embedding_blob,
                content_hash = excluded.content_hash,
                updated_at = excluded.updated_at
            """,
            (
                embedding.id,
                embedding.chunk_id,
                embedding.provider,
                embedding.model_name,
                embedding.embedding_dimension,
                encode_embedding(embedding.embedding),
                embedding.content_hash,
                now,
                now,
            ),
        )

    def _chunks_for_document(self, document_id: str) -> list[sqlite3.Row]:
        with connect_database(self.database_path) as connection:
            return connection.execute(
                "SELECT * FROM knowledge_chunks WHERE document_id = ? ORDER BY chunk_order",
                (document_id,),
            ).fetchall()

    def _document_ids_with_chunks(self) -> list[str]:
        with connect_database(self.database_path) as connection:
            rows = connection.execute("SELECT DISTINCT document_id FROM knowledge_chunks ORDER BY document_id").fetchall()
        return [row["document_id"] for row in rows]

    def _status_by_chunk_id(self, chunks: list[sqlite3.Row]) -> dict[str, EmbeddingStatus]:
        with connect_database(self.database_path) as connection:
            embedding_rows = self._embedding_rows_by_chunk_id(connection)
        return {chunk["id"]: self._status_from_embedding_row(chunk, embedding_rows.get(chunk["id"])) for chunk in chunks}

    def _embedding_rows_by_chunk_id(self, connection: sqlite3.Connection) -> dict[str, sqlite3.Row]:
        rows = connection.execute(
            """
            SELECT * FROM chunk_embeddings
            WHERE provider = ? AND model_name = ?
            """,
            (self.provider.provider_name(), self.provider.model_name()),
        ).fetchall()
        return {row["chunk_id"]: row for row in rows}

    def _status_from_embedding_row(self, chunk: sqlite3.Row, row: sqlite3.Row | None) -> EmbeddingStatus:
        if row is None:
            return EmbeddingStatus.MISSING
        expected_dimension = self.provider.dimension()
        if expected_dimension and int(row["embedding_dimension"] or 0) != expected_dimension:
            return EmbeddingStatus.STALE
        if row["content_hash"] != chunk["content_hash"]:
            return EmbeddingStatus.STALE
        return EmbeddingStatus.VALID

    def _embedding_status_for_chunk_with_connection(self, connection: sqlite3.Connection, chunk: sqlite3.Row) -> EmbeddingStatus:
        row = connection.execute(
            """
            SELECT content_hash, embedding_dimension FROM chunk_embeddings
            WHERE chunk_id = ? AND provider = ? AND model_name = ?
            """,
            (chunk["id"], self.provider.provider_name(), self.provider.model_name()),
        ).fetchone()
        if row is None:
            return EmbeddingStatus.MISSING
        expected_dimension = self.provider.dimension()
        if expected_dimension and int(row["embedding_dimension"] or 0) != expected_dimension:
            return EmbeddingStatus.STALE
        if row["content_hash"] != chunk["content_hash"]:
            return EmbeddingStatus.STALE
        return EmbeddingStatus.VALID
