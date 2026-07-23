from __future__ import annotations

import math
from pathlib import Path

from src.database import connect_database, initialize_database
from src.embedding.models import encode_embedding
from src.vector_index.config import CHROMA_COLLECTION_NAME_MAX_LENGTH, VectorIndexConfig, build_collection_name
from src.vector_index.chroma_store import ChromaVectorStore
from src.vector_index.index_service import IndexService
from src.vector_index.models import (
    EmbeddingProfile,
    VectorIndexNotReadyError,
    VectorIndexStatistics,
    VectorMetadata,
    VectorRecord,
    VectorSearchResult,
)
from src.vector_index.vector_store import vector_fingerprint
from src.vector_index.validator import VectorIndexValidator


class MemoryVectorStore:
    def __init__(self, collection_name: str = "test_collection", persistence_path: Path | None = None) -> None:
        self.collection_name = collection_name
        self.collections: dict[str, dict[str, VectorRecord]] = {}
        self.created = False
        self.persist_directory = persistence_path or Path("memory")

    @property
    def records(self) -> dict[str, VectorRecord]:
        return self.collections.setdefault(self.collection_name, {})

    def create_index(self) -> None:
        self.collections.setdefault(self.collection_name, {})
        self.created = True

    def delete_index(self) -> None:
        self.collections.pop(self.collection_name, None)
        self.created = False

    def index_embeddings(self, records: list[VectorRecord]) -> int:
        indexed = 0
        for record in records:
            if record.chunk_id in self.records:
                continue
            self.records[record.chunk_id] = record
            indexed += 1
        return indexed

    def delete_embeddings(self, chunk_ids: list[str]) -> int:
        deleted = 0
        for chunk_id in chunk_ids:
            if chunk_id in self.records:
                del self.records[chunk_id]
                deleted += 1
        return deleted

    def update_embedding(self, record: VectorRecord) -> None:
        self.records[record.chunk_id] = record

    def search(self, embedding: tuple[float, ...], top_k: int) -> list[VectorSearchResult]:
        scored: list[VectorSearchResult] = []
        for record in self.records.values():
            distance = math.sqrt(sum((left - right) ** 2 for left, right in zip(embedding, record.embedding)))
            scored.append(
                VectorSearchResult(
                    chunk_id=record.chunk_id,
                    score=1.0 / (1.0 + distance),
                    metadata=self._metadata_for(record),
                )
            )
        return sorted(scored, key=lambda result: result.score, reverse=True)[:top_k]

    def count(self) -> int:
        return len(self.collections.get(self.collection_name, {}))

    def statistics(self) -> VectorIndexStatistics:
        return self.statistics_for_collection(self.collection_name)

    def collection_exists(self, collection_name: str | None = None) -> bool:
        return (collection_name or self.collection_name) in self.collections

    def statistics_for_collection(self, collection_name: str) -> VectorIndexStatistics:
        records = self.collections.get(collection_name, {})
        metadata_by_chunk_id = {chunk_id: self._metadata_for(record) for chunk_id, record in records.items()}
        provider_counts: dict[str, int] = {}
        model_counts: dict[str, int] = {}
        dimension_counts: dict[int, int] = {}
        for record in records.values():
            provider_counts[record.provider] = provider_counts.get(record.provider, 0) + 1
            model_counts[record.model] = model_counts.get(record.model, 0) + 1
            dimension_counts[len(record.embedding)] = dimension_counts.get(len(record.embedding), 0) + 1
        return VectorIndexStatistics(
            collection_name=collection_name,
            total_vectors=len(records),
            provider_counts=provider_counts,
            model_counts=model_counts,
            dimension_counts=dimension_counts,
            metadata_by_chunk_id=metadata_by_chunk_id,
        )

    def delete_collection(self, collection_name: str) -> None:
        self.collections.pop(collection_name, None)

    def _metadata_for(self, record: VectorRecord) -> VectorMetadata:
        metadata = dict(record.metadata)
        metadata.update(
            {
                "chunk_id": record.chunk_id,
                "provider": record.provider,
                "model": record.model,
                "content_hash": record.content_hash,
                "dimension": len(record.embedding),
                "vector_fingerprint": vector_fingerprint(record.embedding),
            }
        )
        return metadata


def make_profile(provider: str = "mock", model: str = "mock-model", dimension: int = 3) -> EmbeddingProfile:
    return EmbeddingProfile(provider, model, dimension)


def make_service(
    tmp_path: Path,
    store: MemoryVectorStore | None = None,
    profile: EmbeddingProfile | None = None,
) -> IndexService:
    database_path = tmp_path / "database" / "test.db"
    initialize_database(database_path)
    active_profile = profile or make_profile()
    collection_name = build_collection_name("test_collection", active_profile.provider, active_profile.model, active_profile.dimension)
    active_store = store or MemoryVectorStore(collection_name)
    active_store.collection_name = collection_name
    return IndexService(
        database_path=database_path,
        vector_store=active_store,
        profile=active_profile,
        config=VectorIndexConfig(base_collection_name="test_collection", batch_size=2),
    )


def insert_embedding(
    database_path: Path,
    chunk_id: str,
    vector: tuple[float, ...],
    content_hash: str,
    provider: str = "mock",
    model: str = "mock-model",
    document_id: str = "doc",
    enabled: bool = True,
) -> None:
    now = "2026-01-01T00:00:00+00:00"
    numeric_suffix = "".join(character for character in chunk_id if character.isdigit())
    chunk_order = int(numeric_suffix) if numeric_suffix else 0
    with connect_database(database_path) as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO documents (
                id, file_name, relative_path, category, file_size_bytes, modified_at,
                file_hash, parse_status, discovered_at, last_seen_at, is_enabled,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (document_id, f"{document_id}.pdf", f"{document_id}.pdf", "technical", 1, now, "filehash", "SUCCESS", now, now, 1 if enabled else 0, now, now),
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO document_sections (
                id, document_id, title, normalized_title, level, order_index,
                start_page, end_page, source_type, is_manual, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (f"section-{document_id}", document_id, "Section", "section", 1, 0, 1, 2, "manual", 1, now, now),
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO knowledge_chunks (
                id, document_id, section_id, chunk_order, chunk_type, title, content,
                start_page, end_page, character_count, token_estimate, content_hash,
                quality_status, is_manual, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (chunk_id, document_id, f"section-{document_id}", chunk_order, "section", f"Chunk {chunk_id}", "content", 1, 2, 7, 2, content_hash, "good", 0, now, now),
        )
        connection.execute(
            """
            INSERT OR REPLACE INTO chunk_embeddings (
                id, chunk_id, provider, model_name, embedding_dimension,
                embedding_blob, content_hash, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (f"emb-{chunk_id}", chunk_id, provider, model, len(vector), encode_embedding(vector), content_hash, now, now),
        )
        connection.commit()


def test_provider_abstraction_initializes_store(tmp_path: Path) -> None:
    store = MemoryVectorStore()
    service = make_service(tmp_path, store)

    service.initialize()

    assert not store.created
    service.index_all_documents()
    assert store.created


def test_index_creation_and_duplicate_prevention(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")

    first = service.index_all_documents()
    second = service.index_all_documents()

    assert first.indexed == 1
    assert second.skipped_valid == 1
    assert service.count() == 1


def test_vector_search_returns_nearest_neighbor(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")
    insert_embedding(service.database_path, "chunk1", (9.0, 9.0, 9.0), "hash1")
    service.index_all_documents()

    results = service.search((0.0, 0.0, 0.9), top_k=1)

    assert results[0].chunk_id == "chunk0"
    assert results[0].metadata["chunk_title"] == "Chunk chunk0"


def test_stale_detection_and_rebuild(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")
    service.index_all_documents()

    insert_embedding(service.database_path, "chunk0", (1.0, 1.0, 1.0), "hash1")
    status = service.sync_status()
    summary = service.rebuild_stale()

    assert status.stale == 1
    assert summary.reindexed_stale == 1
    assert service.sync_status().indexed == 1


def test_delete_removed_vectors(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")
    service.index_all_documents()
    with connect_database(service.database_path) as connection:
        connection.execute("DELETE FROM chunk_embeddings WHERE chunk_id = ?", ("chunk0",))
        connection.commit()

    deleted = service.delete_removed_vectors()

    assert deleted == 1
    assert service.count() == 0


def test_statistics(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")
    insert_embedding(service.database_path, "chunk1", (1.0, 1.0, 1.0), "hash1")
    service.index_all_documents()

    statistics = service.statistics()

    assert statistics.total_vectors == 2
    assert statistics.provider_counts["mock"] == 2
    assert statistics.model_counts["mock-model"] == 2
    assert statistics.dimension_counts[3] == 2


def test_validator_reports_missing_orphan_dimension_provider_and_model(tmp_path: Path) -> None:
    store = MemoryVectorStore()
    service = make_service(tmp_path, store)
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")
    insert_embedding(service.database_path, "chunk1", (1.0, 1.0, 1.0), "hash1")
    service.index_document("doc")
    store.records["chunk0"] = VectorRecord("chunk0", (0.0, 1.0), "other", "other-model", "hash0", {})
    del store.records["chunk1"]
    store.records["orphan"] = VectorRecord("orphan", (0.0, 0.0, 0.0), "mock", "mock-model", "hashx", {})

    report = VectorIndexValidator(service.database_path, store, service.profile, service.config.base_collection_name).validate()

    assert "chunk1" in report.missing_vectors
    assert "orphan" in report.orphan_vectors
    assert "chunk0" in report.dimension_mismatches
    assert "chunk0" in report.provider_mismatches
    assert "chunk0" in report.model_mismatches


def test_validator_reports_duplicate_vectors(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")
    insert_embedding(service.database_path, "chunk1", (0.0, 0.0, 1.0), "hash1")
    service.index_all_documents()

    report = VectorIndexValidator(service.database_path, service.vector_store, service.profile, service.config.base_collection_name).validate()

    assert report.duplicate_vectors == ["chunk0", "chunk1"]


def test_collection_name_is_deterministic_for_text_embedding_small() -> None:
    first = build_collection_name("adhesive_engineer_chunks", "openai", "text-embedding-3-small", 1536)
    second = build_collection_name("adhesive_engineer_chunks", "openai", "text-embedding-3-small", 1536)

    assert first == "adhesive_engineer_chunks_openai_text_embedding_3_small_1536"
    assert first == second


def test_collection_name_normalizes_slashes_spaces_and_repeated_separators() -> None:
    name = build_collection_name("base___name", "OpenAI", "vendor/model name", 1536)

    assert name == "base_name_openai_vendor_model_name_1536"


def test_collection_name_changes_by_provider_model_and_dimension() -> None:
    base = build_collection_name("base", "openai", "model", 3)
    names = {
        base,
        build_collection_name("base", "mock", "model", 3),
        build_collection_name("base", "openai", "other-model", 3),
        build_collection_name("base", "openai", "model", 4),
    }

    assert len(names) == 4


def test_long_collection_name_uses_stable_hash_suffix() -> None:
    long_model = "model-" + ("x" * 700)

    first = build_collection_name("base", "openai", long_model, 1536)
    second = build_collection_name("base", "openai", long_model, 1536)

    assert first == second
    assert len(first) <= CHROMA_COLLECTION_NAME_MAX_LENGTH
    assert first.rsplit("_", 1)[-1]


def test_different_dimensions_are_never_inserted_into_same_collection(tmp_path: Path) -> None:
    shared_collections: dict[str, dict[str, VectorRecord]] = {}
    store_3d = MemoryVectorStore()
    store_4d = MemoryVectorStore()
    store_3d.collections = shared_collections
    store_4d.collections = shared_collections
    service_3d = make_service(tmp_path, store_3d, make_profile(dimension=3))
    service_4d = make_service(tmp_path, store_4d, make_profile(dimension=4))
    insert_embedding(service_3d.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")
    insert_embedding(service_3d.database_path, "chunk1", (0.0, 0.0, 1.0, 2.0), "hash1")

    service_3d.index_all_documents()
    service_4d.index_all_documents()

    assert service_3d.vector_store.collection_name != service_4d.vector_store.collection_name
    assert service_3d.statistics().total_vectors == 1
    assert service_4d.statistics().total_vectors == 1


def test_search_uses_only_active_profile_collection(tmp_path: Path) -> None:
    shared_collections: dict[str, dict[str, VectorRecord]] = {}
    store = MemoryVectorStore()
    other_store = MemoryVectorStore()
    store.collections = shared_collections
    other_store.collections = shared_collections
    service = make_service(tmp_path, store, make_profile(dimension=3))
    other_service = make_service(tmp_path, other_store, make_profile(model="other-model", dimension=3))
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")
    insert_embedding(service.database_path, "chunk1", (0.0, 0.0, 0.9), "hash1", model="other-model")
    service.index_all_documents()
    other_service.index_all_documents()

    results = service.search((0.0, 0.0, 0.95), top_k=10)

    assert [result.chunk_id for result in results] == ["chunk0"]


def test_other_profile_collection_is_not_reported_as_active_orphan(tmp_path: Path) -> None:
    shared_collections: dict[str, dict[str, VectorRecord]] = {}
    store = MemoryVectorStore()
    other_store = MemoryVectorStore()
    store.collections = shared_collections
    other_store.collections = shared_collections
    service = make_service(tmp_path, store, make_profile(dimension=3))
    other_service = make_service(tmp_path, other_store, make_profile(dimension=4))
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")
    insert_embedding(service.database_path, "chunk1", (0.0, 0.0, 1.0, 2.0), "hash1")
    service.index_all_documents()
    other_service.index_all_documents()

    assert service.sync_status().orphan == 0


def test_wrong_collection_identity_is_detected(tmp_path: Path) -> None:
    store = MemoryVectorStore("wrong_collection")
    service = make_service(tmp_path, store, make_profile(dimension=3))
    store.collection_name = "wrong_collection"
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")
    service.index_all_documents()

    report = VectorIndexValidator(service.database_path, store, service.profile, service.config.base_collection_name).validate()

    assert report.collection_identity_mismatches == ["chunk0"]


def test_repeated_migration_is_idempotent_and_legacy_is_not_deleted(tmp_path: Path) -> None:
    store = MemoryVectorStore()
    service = make_service(tmp_path, store, make_profile(dimension=3))
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")
    legacy_record = VectorRecord("chunk0", (0.0, 0.0, 1.0), "mock", "mock-model", "hash0", {})
    store.collections[service.config.base_collection_name] = {"chunk0": legacy_record}

    first = service.migrate_legacy_collection()
    second = service.migrate_legacy_collection()

    assert first.migration_verified
    assert second.migration_verified
    assert service.statistics().total_vectors == 1
    assert store.collection_exists(service.config.base_collection_name)


def test_legacy_removal_is_blocked_before_verified_migration(tmp_path: Path) -> None:
    service = make_service(tmp_path)

    try:
        service.remove_migrated_legacy_collection()
    except RuntimeError as exc:
        assert "blocked" in str(exc)
    else:
        raise AssertionError("Expected legacy removal to be blocked.")


def test_mixed_legacy_metadata_blocks_migration(tmp_path: Path) -> None:
    store = MemoryVectorStore()
    service = make_service(tmp_path, store, make_profile(dimension=3))
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")
    store.collections[service.config.base_collection_name] = {
        "chunk0": VectorRecord("chunk0", (0.0, 0.0, 1.0), "mock", "mock-model", "hash0", {}),
        "chunk1": VectorRecord("chunk1", (0.0, 0.0, 1.0), "other", "mock-model", "hash1", {}),
    }

    status = service.legacy_status()

    assert status.detected
    assert not status.profile_complete
    assert "mixed" in (status.blocked_reason or "")


def test_new_collection_survives_client_restart(tmp_path: Path) -> None:
    shared_collections: dict[str, dict[str, VectorRecord]] = {}
    first_store = MemoryVectorStore()
    first_store.collections = shared_collections
    first_service = make_service(tmp_path, first_store, make_profile(dimension=3))
    insert_embedding(first_service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")
    first_service.index_all_documents()

    second_store = MemoryVectorStore()
    second_store.collections = shared_collections
    second_service = make_service(tmp_path, second_store, make_profile(dimension=3))

    assert second_service.statistics().total_vectors == 1


class FakeNotFoundError(RuntimeError):
    pass


class FakeChromaCollection:
    def __init__(self, records: dict[str, VectorRecord]) -> None:
        self.records = records

    def count(self) -> int:
        return len(self.records)

    def get(self, include: list[str]) -> dict[str, list[object]]:
        return {
            "ids": list(self.records),
            "metadatas": [
                {
                    "chunk_id": record.chunk_id,
                    "provider": record.provider,
                    "model": record.model,
                    "content_hash": record.content_hash,
                    "dimension": len(record.embedding),
                    "vector_fingerprint": vector_fingerprint(record.embedding),
                }
                for record in self.records.values()
            ],
        }

    def query(self, query_embeddings: list[list[float]], n_results: int, include: list[str]) -> dict[str, list[list[object]]]:
        return {"ids": [[]], "metadatas": [[]], "distances": [[]]}


class FakeChromaClient:
    def __init__(self, not_found_error: type[BaseException] = FakeNotFoundError) -> None:
        self.collections: dict[str, dict[str, VectorRecord]] = {}
        self.not_found_error = not_found_error
        self.raise_unrelated = False

    def get_collection(self, name: str) -> FakeChromaCollection:
        if self.raise_unrelated:
            raise PermissionError("database locked")
        if name not in self.collections:
            raise self.not_found_error(f"Collection [{name}] does not exist")
        return FakeChromaCollection(self.collections[name])

    def get_or_create_collection(self, name: str, metadata: dict[str, str]) -> FakeChromaCollection:
        self.collections.setdefault(name, {})
        return FakeChromaCollection(self.collections[name])

    def delete_collection(self, name: str) -> None:
        if name not in self.collections:
            raise self.not_found_error(f"Collection [{name}] does not exist")
        del self.collections[name]


class FakeChromaVectorStore(ChromaVectorStore):
    def __init__(self, tmp_path: Path, client: FakeChromaClient) -> None:
        super().__init__(tmp_path, make_profile(), VectorIndexConfig(base_collection_name="test_collection"))
        self.client = client

    def _client(self) -> FakeChromaClient:
        return self.client


def test_chroma_collection_exists_false_for_missing_collection(tmp_path: Path) -> None:
    store = FakeChromaVectorStore(tmp_path, FakeChromaClient())

    assert not store.collection_exists()


def test_chroma_collection_exists_true_for_existing_collection(tmp_path: Path) -> None:
    client = FakeChromaClient()
    store = FakeChromaVectorStore(tmp_path, client)
    client.collections[store.collection_name] = {}

    assert store.collection_exists()


def test_chroma_collection_exists_reraises_unrelated_errors(tmp_path: Path) -> None:
    client = FakeChromaClient()
    client.raise_unrelated = True
    store = FakeChromaVectorStore(tmp_path, client)

    try:
        store.collection_exists()
    except PermissionError as exc:
        assert "database locked" in str(exc)
    else:
        raise AssertionError("Expected unrelated Chroma error to be re-raised.")


def test_chroma_statistics_metadata_and_count_are_safe_for_missing_collection(tmp_path: Path) -> None:
    store = FakeChromaVectorStore(tmp_path, FakeChromaClient())

    statistics = store.statistics()

    assert statistics.total_vectors == 0
    assert statistics.metadata_by_chunk_id == {}
    assert store._metadata_by_chunk_id(store.collection_name) == {}
    assert store.count() == 0
    assert not store.collection_exists()


def test_chroma_search_before_build_raises_sanitized_not_ready(tmp_path: Path) -> None:
    store = FakeChromaVectorStore(tmp_path, FakeChromaClient())

    try:
        store.search((0.0, 0.0, 1.0), top_k=1)
    except VectorIndexNotReadyError as exc:
        assert str(exc) == "Active vector collection has not been built yet. Build or migrate the index first."
    else:
        raise AssertionError("Expected VectorIndexNotReadyError.")


def test_sync_status_reports_all_embeddings_missing_when_active_collection_absent(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    for index in range(495):
        insert_embedding(service.database_path, f"chunk{index}", (0.0, 0.0, 1.0), f"hash{index}")

    status = service.sync_status()

    assert status.total_embeddings == 495
    assert status.indexed == 0
    assert status.missing == 495
    assert status.stale == 0
    assert status.orphan == 0
    assert not service.vector_store.collection_exists()


def test_legacy_exists_while_active_collection_is_missing(tmp_path: Path) -> None:
    store = MemoryVectorStore()
    service = make_service(tmp_path, store)
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")
    store.collections[service.config.base_collection_name] = {
        "chunk0": VectorRecord("chunk0", (0.0, 0.0, 1.0), "mock", "mock-model", "hash0", {})
    }

    status = service.sync_status()
    legacy = service.legacy_status()

    assert status.missing == 1
    assert not store.collection_exists(service.vector_store.collection_name)
    assert legacy.detected
    assert legacy.profile_matches_active


def test_status_rendering_does_not_create_active_collection(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")

    service.sync_status()
    service.statistics()
    service.legacy_status()

    assert not service.vector_store.collection_exists()


def test_search_before_build_gives_sanitized_not_ready_message(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")

    try:
        service.search((0.0, 0.0, 1.0), top_k=1)
    except VectorIndexNotReadyError as exc:
        assert str(exc) == "Active vector collection has not been built yet. Build or migrate the index first."
    else:
        raise AssertionError("Expected VectorIndexNotReadyError.")


def test_build_after_missing_state_creates_active_collection_and_repeated_build_is_idempotent(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_embedding(service.database_path, "chunk0", (0.0, 0.0, 1.0), "hash0")
    assert not service.vector_store.collection_exists()

    first = service.index_all_documents()
    second = service.index_all_documents()

    assert service.vector_store.collection_exists()
    assert first.indexed == 1
    assert second.indexed == 0
    assert second.skipped_valid == 1
    assert service.count() == 1


def test_index_all_documents_excludes_disabled_documents_from_vector_writes(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_embedding(service.database_path, "enabled_chunk", (0.0, 0.0, 1.0), "hash0", document_id="enabled_doc", enabled=True)
    insert_embedding(service.database_path, "disabled_chunk", (1.0, 0.0, 0.0), "hash1", document_id="disabled_doc", enabled=False)

    summary = service.index_all_documents()

    assert summary.total_embeddings == 1
    assert summary.indexed == 1
    assert set(service.vector_store.records) == {"enabled_chunk"}
    assert service.indexed_document_ids(["enabled_doc", "disabled_doc"]) == {"enabled_doc"}


def test_index_documents_uses_prepared_enabled_document_ids_as_authoritative_set(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    insert_embedding(service.database_path, "enabled_chunk", (0.0, 0.0, 1.0), "hash0", document_id="enabled_doc", enabled=True)
    insert_embedding(service.database_path, "other_enabled_chunk", (0.0, 1.0, 0.0), "hash1", document_id="other_enabled_doc", enabled=True)
    insert_embedding(service.database_path, "disabled_chunk", (1.0, 0.0, 0.0), "hash2", document_id="disabled_doc", enabled=False)

    summary = service.index_documents(["enabled_doc"])

    assert summary.total_embeddings == 1
    assert service.vector_store.records.keys() == {"enabled_chunk"}
    assert service.indexed_document_ids(["enabled_doc", "other_enabled_doc", "disabled_doc"]) == {"enabled_doc"}
