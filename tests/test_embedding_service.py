from __future__ import annotations

from pathlib import Path

from src.database import connect_database, initialize_database
from src.embedding.config import EmbeddingConfig
from src.embedding.embedding_service import EmbeddingService
from src.embedding.models import EmbeddingStatus, decode_embedding
from src.embedding.validator import validate_embedding_blob, validate_embedding_row


class MockEmbeddingProvider:
    def __init__(self, dimension: int = 3) -> None:
        self.batches: list[list[str]] = []
        self._dimension = dimension

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        self.batches.append(texts)
        return [tuple(float(len(text) + index) for index in range(self._dimension)) for text in texts]

    def dimension(self) -> int:
        return self._dimension

    def model_name(self) -> str:
        return "mock-model"

    def provider_name(self) -> str:
        return "mock"


def make_service(tmp_path: Path, provider: MockEmbeddingProvider | None = None, batch_size: int = 2) -> EmbeddingService:
    database_path = tmp_path / "database" / "test.db"
    initialize_database(database_path)
    return EmbeddingService(database_path, provider or MockEmbeddingProvider(), EmbeddingConfig(provider="mock", model_name="mock-model", batch_size=batch_size))


def insert_chunk(database_path: Path, document_id: str, chunk_id: str, content: str, content_hash: str) -> None:
    with connect_database(database_path) as connection:
        now = "2026-01-01T00:00:00+00:00"
        connection.execute(
            """
            INSERT OR IGNORE INTO documents (
                id, file_name, relative_path, category, file_size_bytes, modified_at,
                file_hash, parse_status, discovered_at, last_seen_at, is_enabled,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (document_id, f"{document_id}.pdf", f"{document_id}.pdf", "technical", 1, now, "filehash", "SUCCESS", now, now, 1, now, now),
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO document_sections (
                id, document_id, title, normalized_title, level, order_index,
                start_page, end_page, source_type, is_manual, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (f"section-{document_id}", document_id, "Section", "section", 1, 0, 1, 1, "manual", 1, now, now),
        )
        connection.execute(
            """
            INSERT INTO knowledge_chunks (
                id, document_id, section_id, chunk_order, chunk_type, title, content,
                start_page, end_page, character_count, token_estimate, content_hash,
                quality_status, is_manual, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (chunk_id, document_id, f"section-{document_id}", int(chunk_id[-1]) if chunk_id[-1].isdigit() else 0, "section", "Chunk", content, 1, 1, len(content), 10, content_hash, "good", 0, now, now),
        )
        connection.commit()


def test_chunk_embeddings_table_initialization(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"

    initialize_database(database_path)

    with connect_database(database_path) as connection:
        row = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = ? AND name = ?",
            ("table", "chunk_embeddings"),
        ).fetchone()
    assert row["name"] == "chunk_embeddings"


def test_provider_abstraction_and_batching(tmp_path: Path) -> None:
    provider = MockEmbeddingProvider()
    service = make_service(tmp_path, provider, batch_size=2)
    for index in range(5):
        insert_chunk(service.database_path, "doc", f"chunk{index}", f"content {index}", f"hash{index}")

    summary = service.generate_for_document("doc")

    assert summary.embedded_chunks == 5
    assert [len(batch) for batch in provider.batches] == [2, 2, 1]


def test_missing_valid_and_stale_status_detection(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_chunk(service.database_path, "doc", "chunk0", "content", "hash0")
    chunk = service._chunks_for_document("doc")[0]

    assert service.embedding_status_for_chunk(chunk) == EmbeddingStatus.MISSING
    service.generate_for_document("doc")
    chunk = service._chunks_for_document("doc")[0]
    assert service.embedding_status_for_chunk(chunk) == EmbeddingStatus.VALID

    with connect_database(service.database_path) as connection:
        connection.execute("UPDATE knowledge_chunks SET content_hash = ? WHERE id = ?", ("hash1", "chunk0"))
        connection.commit()
    chunk = service._chunks_for_document("doc")[0]
    assert service.embedding_status_for_chunk(chunk) == EmbeddingStatus.STALE


def test_duplicate_embeddings_are_prevented(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_chunk(service.database_path, "doc", "chunk0", "content", "hash0")

    service.generate_for_document("doc")
    service.generate_for_document("doc")

    with connect_database(service.database_path) as connection:
        count = connection.execute("SELECT COUNT(*) AS count FROM chunk_embeddings").fetchone()["count"]
    assert count == 1


def test_regeneration_updates_stale_embedding(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_chunk(service.database_path, "doc", "chunk0", "content", "hash0")
    service.generate_for_document("doc")

    with connect_database(service.database_path) as connection:
        connection.execute("UPDATE knowledge_chunks SET content = ?, content_hash = ? WHERE id = ?", ("changed content", "hash1", "chunk0"))
        connection.commit()
    summary = service.regenerate_stale_for_document("doc")

    assert summary.embedded_chunks == 1
    chunk = service._chunks_for_document("doc")[0]
    assert service.embedding_status_for_chunk(chunk) == EmbeddingStatus.VALID


def test_status_refresh_counts(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_chunk(service.database_path, "doc", "chunk0", "content", "hash0")
    insert_chunk(service.database_path, "doc", "chunk1", "content", "hash1")
    service.generate_for_document("doc")
    with connect_database(service.database_path) as connection:
        connection.execute("UPDATE knowledge_chunks SET content_hash = ? WHERE id = ?", ("hash2", "chunk1"))
        connection.commit()

    status = service.list_document_statuses()[0]

    assert status.chunk_count == 2
    assert status.embedded == 1
    assert status.stale == 1
    assert status.missing == 0


def test_embedding_preview_does_not_expose_vector(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_chunk(service.database_path, "doc", "chunk0", "content", "hash0")
    service.generate_for_document("doc")

    preview = service.list_embedding_previews("doc")[0]

    assert preview.status == EmbeddingStatus.VALID
    assert preview.dimension == 3
    assert not hasattr(preview, "embedding")


def test_validator_checks_dimension_hash_and_blob(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_chunk(service.database_path, "doc", "chunk0", "content", "hash0")
    service.generate_for_document("doc")

    with connect_database(service.database_path) as connection:
        row = connection.execute("SELECT * FROM chunk_embeddings").fetchone()

    assert validate_embedding_blob(row["embedding_blob"], 3)
    assert decode_embedding(row["embedding_blob"])
    assert validate_embedding_row(row, 3, "hash0") == []
    assert "dimension_mismatch" in validate_embedding_row(row, 4, "hash0")
    assert "stale_hash" in validate_embedding_row(row, 3, "changed")
