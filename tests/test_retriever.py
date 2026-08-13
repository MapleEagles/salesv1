from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from src.database import connect_database, initialize_database
from src.retrieval.filters import deduplicate_sections
from src.retrieval.models import RetrievalDiagnostics, RetrievalQuery, RetrievalResult, RetrievalStatus, RetrievedChunk
from src.retrieval.retriever import Retriever, distance_to_similarity
from src.retrieval.validator import RetrievalValidator
from src.vector_index.config import VectorIndexConfig
from src.vector_index.models import EmbeddingProfile, VectorIndexNotReadyError, VectorIndexStatistics, VectorMetadata, VectorSearchResult


class MockEmbeddingProvider:
    def __init__(self, provider: str = "mock", model: str = "mock-model", dimension: int = 3, fail: bool = False) -> None:
        self._provider = provider
        self._model = model
        self._dimension = dimension
        self.fail = fail
        self.calls: list[str] = []

    def embed(self, text: str) -> tuple[float, ...]:
        self.calls.append(text)
        if self.fail:
            raise RuntimeError("provider failed\nraw traceback should be hidden")
        return tuple(float(index) for index in range(self._dimension))

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        return [self.embed(text) for text in texts]

    def dimension(self) -> int:
        return self._dimension

    def model_name(self) -> str:
        return self._model

    def provider_name(self) -> str:
        return self._provider


class LazyDimensionEmbeddingProvider(MockEmbeddingProvider):
    def __init__(self, provider: str = "ollama", model: str = "bge-m3:latest", actual_dimension: int = 1024) -> None:
        super().__init__(provider=provider, model=model, dimension=actual_dimension)
        self.initialized = False

    def embed(self, text: str) -> tuple[float, ...]:
        self.initialized = True
        return super().embed(text)

    def dimension(self) -> int:
        return self._dimension if self.initialized else 0


class MockVectorStore:
    def __init__(
        self,
        results: list[VectorSearchResult] | None = None,
        exists: bool = True,
        fail: bool = False,
        dimension_counts: dict[int, int] | None = None,
    ) -> None:
        self.results = results or []
        self.exists = exists
        self.fail = fail
        self.dimension_counts = dimension_counts or {}
        self.search_calls: list[tuple[tuple[float, ...], int]] = []
        self.collection_name = "mock_collection"
        self.profile_updates: list[EmbeddingProfile] = []

    def create_index(self) -> None:
        pass

    def delete_index(self) -> None:
        pass

    def index_embeddings(self, records: list[object]) -> int:
        return 0

    def delete_embeddings(self, chunk_ids: list[str]) -> int:
        return 0

    def update_embedding(self, record: object) -> None:
        pass

    def search(self, embedding: tuple[float, ...], top_k: int) -> list[VectorSearchResult]:
        self.search_calls.append((embedding, top_k))
        if self.fail:
            raise RuntimeError("vector search failed\nprivate backend detail")
        if not self.exists:
            raise VectorIndexNotReadyError("Active vector collection has not been built yet. Build or migrate the index first.")
        return self.results[:top_k]

    def count(self) -> int:
        return len(self.results) if self.exists else 0

    def statistics(self) -> VectorIndexStatistics:
        return VectorIndexStatistics("mock_collection", self.count(), {}, {}, self.dimension_counts, {})

    def collection_exists(self, collection_name: str | None = None) -> bool:
        return self.exists

    def statistics_for_collection(self, collection_name: str) -> VectorIndexStatistics:
        return self.statistics()

    def update_profile(self, profile: EmbeddingProfile) -> None:
        self.profile_updates.append(profile)

    def delete_collection(self, collection_name: str) -> None:
        pass


def make_profile(provider: str = "mock", model: str = "mock-model", dimension: int = 3) -> EmbeddingProfile:
    return EmbeddingProfile(provider, model, dimension)


def make_retriever(
    tmp_path: Path,
    provider: MockEmbeddingProvider | None = None,
    store: MockVectorStore | None = None,
    profile: EmbeddingProfile | None = None,
) -> Retriever:
    database_path = tmp_path / "database" / "test.db"
    initialize_database(database_path)
    return Retriever(
        database_path,
        provider or MockEmbeddingProvider(),
        store or MockVectorStore(),
        profile or make_profile(),
        VectorIndexConfig(base_collection_name="mock_collection", batch_size=2, distance_metric="cosine"),
    )


def insert_chunk(
    database_path: Path,
    chunk_id: str,
    content: str,
    document_id: str = "doc",
    section_id: str | None = None,
    chunk_order: int = 0,
    chunk_type: str = "section",
) -> None:
    section = section_id or f"section-{document_id}"
    now = "2026-01-01T00:00:00+00:00"
    with connect_database(database_path) as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO documents (
                id, file_name, relative_path, category, file_size_bytes, modified_at,
                file_hash, parse_status, discovered_at, last_seen_at, is_enabled,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (document_id, f"{document_id}.pdf", f"{document_id}.pdf", "technical", 1, now, "hash", "SUCCESS", now, now, 1, now, now),
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO document_sections (
                id, document_id, title, normalized_title, level, order_index,
                start_page, end_page, source_type, is_manual, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (section, document_id, f"Section {section}", section, 1, 0, 1, 2, "manual", 1, now, now),
        )
        connection.execute(
            """
            INSERT OR REPLACE INTO knowledge_chunks (
                id, document_id, section_id, chunk_order, chunk_type, title, content,
                start_page, end_page, character_count, token_estimate, content_hash,
                quality_status, is_manual, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (chunk_id, document_id, section, chunk_order, chunk_type, f"Title {chunk_id}", content, 1, 2, len(content), 10, f"hash-{chunk_id}", "good", 0, now, now),
        )
        connection.commit()


def set_section_title(database_path: Path, section_id: str, title: str) -> None:
    with connect_database(database_path) as connection:
        connection.execute(
            "UPDATE document_sections SET title = ?, normalized_title = ? WHERE id = ?",
            (title, title, section_id),
        )
        connection.commit()


def vector_result(chunk_id: str, distance: float, metadata: VectorMetadata | None = None) -> VectorSearchResult:
    return VectorSearchResult(chunk_id, distance_to_similarity(distance, "cosine"), metadata or {}, raw_distance=distance)


def test_empty_query_does_not_embed_or_search(tmp_path: Path) -> None:
    provider = MockEmbeddingProvider()
    store = MockVectorStore()
    retriever = make_retriever(tmp_path, provider, store)

    result = retriever.retrieve(RetrievalQuery("   "))

    assert result.diagnostics.status == RetrievalStatus.EMPTY_QUERY
    assert provider.calls == []
    assert store.search_calls == []


def test_missing_collection_returns_not_ready(tmp_path: Path) -> None:
    retriever = make_retriever(tmp_path, store=MockVectorStore(exists=False))

    result = retriever.retrieve(RetrievalQuery("query"))

    assert result.diagnostics.status == RetrievalStatus.NOT_READY
    assert "Build or migrate" in result.diagnostics.message


def test_successful_retrieval_and_top_k(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk0", 0.1), vector_result("chunk1", 0.2)])
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk0", "best")
    insert_chunk(retriever.database_path, "chunk1", "second", chunk_order=1)

    result = retriever.retrieve(RetrievalQuery("query", top_k=1, fetch_k=2, title_weight=0.0))

    assert result.diagnostics.status == RetrievalStatus.SUCCESS
    assert [chunk.chunk_id for chunk in result.chunks] == ["chunk0"]
    assert result.chunks[0].raw_distance == 0.1
    assert result.chunks[0].similarity_score == distance_to_similarity(0.1, "cosine")
    assert result.chunks[0].vector_score == distance_to_similarity(0.1, "cosine")
    assert result.chunks[0].final_score == result.chunks[0].similarity_score
    assert store.search_calls[0][1] == 2


def test_title_weight_zero_reproduces_vector_ranking(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk_a", 0.1), vector_result("chunk_b", 0.2)])
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk_a", "a", section_id="sec-a")
    insert_chunk(retriever.database_path, "chunk_b", "b", section_id="sec-b", chunk_order=1)
    set_section_title(retriever.database_path, "sec-a", "Unrelated")
    set_section_title(retriever.database_path, "sec-b", "query")

    result = retriever.retrieve(RetrievalQuery("query", top_k=2, fetch_k=2, title_weight=0.0))

    assert [chunk.chunk_id for chunk in result.chunks] == ["chunk_a", "chunk_b"]


def test_final_score_formula_and_vector_score_preserved(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk0", 0.25)])
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk0", "content", section_id="sec")
    set_section_title(retriever.database_path, "sec", "query")

    result = retriever.retrieve(RetrievalQuery("query", title_weight=0.1))
    chunk = result.chunks[0]
    expected_vector = distance_to_similarity(0.25, "cosine")

    assert chunk.vector_score == expected_vector
    assert chunk.title_score == 1.0
    assert chunk.final_score == (0.9 * expected_vector) + 0.1
    assert chunk.similarity_score == chunk.final_score


def test_stable_tie_ordering_uses_original_candidate_order(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk_b", 0.1), vector_result("chunk_a", 0.1)])
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk_b", "b", section_id="sec-b")
    insert_chunk(retriever.database_path, "chunk_a", "a", section_id="sec-a", chunk_order=1)
    set_section_title(retriever.database_path, "sec-b", "same")
    set_section_title(retriever.database_path, "sec-a", "same")

    result = retriever.retrieve(RetrievalQuery("same", top_k=2, fetch_k=2, title_weight=0.1))

    assert [chunk.chunk_id for chunk in result.chunks] == ["chunk_b", "chunk_a"]


def test_invalid_title_weight_rejected(tmp_path: Path) -> None:
    retriever = make_retriever(tmp_path)

    result = retriever.retrieve(RetrievalQuery("query", title_weight=0.31))

    assert result.diagnostics.status == RetrievalStatus.CONFIGURATION_ERROR
    assert "title_weight" in result.diagnostics.message


def test_deterministic_ranking_tie_breaks(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk_b", 0.1), vector_result("chunk_a", 0.1)])
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk_b", "b", document_id="doc2", section_id="section2")
    insert_chunk(retriever.database_path, "chunk_a", "a", document_id="doc1", section_id="section1")

    result = retriever.retrieve(RetrievalQuery("query", top_k=2, fetch_k=2, title_weight=0.0))

    assert [chunk.chunk_id for chunk in result.chunks] == ["chunk_a", "chunk_b"]


def test_similarity_threshold_and_filters(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk0", 0.1), vector_result("chunk1", 3.0), vector_result("chunk2", 0.2)])
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk0", "keep", document_id="doc1", section_id="sec1", chunk_type="section")
    insert_chunk(retriever.database_path, "chunk1", "low", document_id="doc1", section_id="sec1", chunk_order=1)
    insert_chunk(retriever.database_path, "chunk2", "wrong type", document_id="doc1", section_id="sec2", chunk_order=2, chunk_type="list")

    result = retriever.retrieve(
        RetrievalQuery(
            "query",
            top_k=5,
            fetch_k=5,
            minimum_similarity=0.5,
            document_ids=("doc1",),
            section_ids=("sec1",),
            chunk_types=("section",),
        )
    )

    assert [chunk.chunk_id for chunk in result.chunks] == ["chunk0"]


def test_document_section_and_chunk_type_filters(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk0", 0.1), vector_result("chunk1", 0.2), vector_result("chunk2", 0.3)])
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk0", "doc", document_id="doc1", section_id="sec1", chunk_type="section")
    insert_chunk(retriever.database_path, "chunk1", "section", document_id="doc2", section_id="sec2", chunk_order=1, chunk_type="section")
    insert_chunk(retriever.database_path, "chunk2", "type", document_id="doc1", section_id="sec3", chunk_order=2, chunk_type="list")

    document_result = retriever.retrieve(RetrievalQuery("query", document_ids=("doc1",), top_k=5, fetch_k=5))
    section_result = retriever.retrieve(RetrievalQuery("query", section_ids=("sec2",), top_k=5, fetch_k=5))
    type_result = retriever.retrieve(RetrievalQuery("query", chunk_types=("list",), top_k=5, fetch_k=5))

    assert [chunk.chunk_id for chunk in document_result.chunks] == ["chunk0", "chunk2"]
    assert [chunk.chunk_id for chunk in section_result.chunks] == ["chunk1"]
    assert [chunk.chunk_id for chunk in type_result.chunks] == ["chunk2"]


def test_duplicate_and_identical_text_suppression(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk0", 0.1), vector_result("chunk0", 0.2), vector_result("chunk1", 0.3)])
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk0", "Same text")
    insert_chunk(retriever.database_path, "chunk1", " same   text ", chunk_order=1)

    result = retriever.retrieve(RetrievalQuery("query", top_k=5, fetch_k=5))

    assert [chunk.chunk_id for chunk in result.chunks] == ["chunk0"]


def test_multiple_chunks_with_same_section_id_produce_one_final_result(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk_low", 0.4), vector_result("chunk_high", 0.1), vector_result("chunk_other", 0.2)])
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk_low", "low", section_id="same-section", chunk_order=0)
    insert_chunk(retriever.database_path, "chunk_high", "high", section_id="same-section", chunk_order=1)
    insert_chunk(retriever.database_path, "chunk_other", "other", section_id="other-section", chunk_order=2)

    result = retriever.retrieve(RetrievalQuery("query", top_k=5, fetch_k=5))

    assert [chunk.chunk_id for chunk in result.chunks] == ["chunk_high", "chunk_other"]
    assert result.diagnostics.section_duplicates_removed == 1
    assert result.diagnostics.unique_sections == 2


def test_section_dedup_retains_highest_final_score(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk_vector", 0.1), vector_result("chunk_title", 0.2)])
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk_vector", "vector", section_id="same-section", chunk_order=0)
    insert_chunk(retriever.database_path, "chunk_title", "title", section_id="same-section", chunk_order=1)
    set_section_title(retriever.database_path, "same-section", "query")

    result = retriever.retrieve(RetrievalQuery("query", top_k=5, fetch_k=5, title_weight=0.1))

    assert [chunk.chunk_id for chunk in result.chunks] == ["chunk_vector"]
    assert result.chunks[0].final_score is not None


def test_section_deduplication_occurs_before_top_k_truncation(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk_a1", 0.1), vector_result("chunk_a2", 0.2), vector_result("chunk_b", 0.3)])
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk_a1", "a1", section_id="section-a", chunk_order=0)
    insert_chunk(retriever.database_path, "chunk_a2", "a2", section_id="section-a", chunk_order=1)
    insert_chunk(retriever.database_path, "chunk_b", "b", section_id="section-b", chunk_order=2)

    result = retriever.retrieve(RetrievalQuery("query", top_k=2, fetch_k=3))

    assert [chunk.chunk_id for chunk in result.chunks] == ["chunk_a1", "chunk_b"]
    assert result.diagnostics.returned == 2


def test_results_from_different_sections_are_retained(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk_a", 0.1), vector_result("chunk_b", 0.2), vector_result("chunk_c", 0.3)])
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk_a", "a", section_id="section-a", chunk_order=0)
    insert_chunk(retriever.database_path, "chunk_b", "b", section_id="section-b", chunk_order=1)
    insert_chunk(retriever.database_path, "chunk_c", "c", section_id="section-c", chunk_order=2)

    result = retriever.retrieve(RetrievalQuery("query", top_k=5, fetch_k=5))

    assert [chunk.chunk_id for chunk in result.chunks] == ["chunk_a", "chunk_b", "chunk_c"]
    assert result.diagnostics.section_duplicates_removed == 0


def test_section_deduplication_falls_back_to_document_and_normalized_title() -> None:
    first = RetrievedChunk("chunk0", "doc", "doc.pdf", "", " Same   Section ", "section", "a", 0, 0.1, 0.9, {})
    second = RetrievedChunk("chunk1", "doc", "doc.pdf", "", "Same Section", "section", "b", 0, 0.2, 0.8, {})
    other_document = RetrievedChunk("chunk2", "other-doc", "other.pdf", "", "Same Section", "section", "c", 0, 0.3, 0.7, {})

    deduplicated = deduplicate_sections([first, second, other_document])

    assert [chunk.chunk_id for chunk in deduplicated] == ["chunk0", "chunk2"]


def test_section_deduplication_missing_section_metadata_falls_back_safely() -> None:
    first = RetrievedChunk("chunk0", "", "doc.pdf", "", "", "section", "a", 0, 0.1, 0.9, {})
    second = RetrievedChunk("chunk1", "", "doc.pdf", "", "", "section", "b", 0, 0.2, 0.8, {})

    deduplicated = deduplicate_sections([first, second])

    assert [chunk.chunk_id for chunk in deduplicated] == ["chunk0", "chunk1"]


def test_neighbor_expansion(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk1", 0.1)])
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk0", "previous", chunk_order=0)
    insert_chunk(retriever.database_path, "chunk1", "hit", chunk_order=1)
    insert_chunk(retriever.database_path, "chunk2", "next", chunk_order=2)

    result = retriever.retrieve(RetrievalQuery("query", include_neighbors=True))

    assert [neighbor.direction for neighbor in result.chunks[0].neighbors] == ["previous", "next"]
    assert [neighbor.chunk_id for neighbor in result.chunks[0].neighbors] == ["chunk0", "chunk2"]


def test_include_neighbors_does_not_create_duplicate_ranked_sections(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk1", 0.1), vector_result("chunk2", 0.2)])
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk0", "previous", section_id="same-section", chunk_order=0)
    insert_chunk(retriever.database_path, "chunk1", "hit", section_id="same-section", chunk_order=1)
    insert_chunk(retriever.database_path, "chunk2", "duplicate ranked candidate", section_id="same-section", chunk_order=2)

    result = retriever.retrieve(RetrievalQuery("query", top_k=5, fetch_k=5, include_neighbors=True))

    assert [chunk.chunk_id for chunk in result.chunks] == ["chunk1"]
    assert [neighbor.chunk_id for neighbor in result.chunks[0].neighbors] == ["chunk0", "chunk2"]
    assert result.diagnostics.section_duplicates_removed == 1


def test_missing_api_key_for_openai_provider(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("src.embedding.config.DOTENV_PATH", tmp_path / ".env")
    provider = MockEmbeddingProvider(provider="openai", model="text-embedding-3-small", dimension=1536)
    retriever = make_retriever(tmp_path, provider=provider, profile=EmbeddingProfile("openai", "text-embedding-3-small", 1536))

    result = retriever.retrieve(RetrievalQuery("query"))

    assert result.diagnostics.status == RetrievalStatus.CONFIGURATION_ERROR
    assert "No OpenAI API key is configured" in result.diagnostics.message
    assert provider.calls == []


def test_ollama_lazy_dimension_embeds_before_dimension_validation_and_searches(tmp_path: Path) -> None:
    provider = LazyDimensionEmbeddingProvider(actual_dimension=1024)
    store = MockVectorStore([vector_result("chunk0", 0.1)], dimension_counts={1024: 1})
    retriever = make_retriever(
        tmp_path,
        provider=provider,
        store=store,
        profile=EmbeddingProfile("ollama", "bge-m3:latest", 1024),
    )
    insert_chunk(retriever.database_path, "chunk0", "evidence")

    result = retriever.retrieve(RetrievalQuery("query"))

    assert result.diagnostics.status == RetrievalStatus.SUCCESS
    assert provider.calls == ["query"]
    assert store.search_calls
    assert result.diagnostics.provider_dimension_before_embed == 0
    assert result.diagnostics.query_embedding_dimension == 1024
    assert result.diagnostics.active_dimension == 1024
    assert "dimension does not match" not in result.diagnostics.message


def test_true_query_dimension_mismatch_fails_before_chroma_query(tmp_path: Path) -> None:
    provider = MockEmbeddingProvider(provider="ollama", model="bge-m3:latest", dimension=768)
    store = MockVectorStore([vector_result("chunk0", 0.1)], dimension_counts={1024: 1})
    retriever = make_retriever(
        tmp_path,
        provider=provider,
        store=store,
        profile=EmbeddingProfile("ollama", "bge-m3:latest", 1024),
    )

    result = retriever.retrieve(RetrievalQuery("query"))

    assert result.diagnostics.status == RetrievalStatus.CONFIGURATION_ERROR
    assert "provider=ollama" in result.diagnostics.message
    assert "model=bge-m3:latest" in result.diagnostics.message
    assert "query_dimension=768" in result.diagnostics.message
    assert "active_profile_dimension=1024" in result.diagnostics.message
    assert "active_collection=mock_collection" in result.diagnostics.message
    assert store.search_calls == []


def test_provider_mismatch_fails_before_embedding_or_search(tmp_path: Path) -> None:
    provider = MockEmbeddingProvider(provider="openai", model="bge-m3:latest", dimension=1024)
    store = MockVectorStore([vector_result("chunk0", 0.1)], dimension_counts={1024: 1})
    retriever = make_retriever(
        tmp_path,
        provider=provider,
        store=store,
        profile=EmbeddingProfile("ollama", "bge-m3:latest", 1024),
    )

    result = retriever.retrieve(RetrievalQuery("query"))

    assert result.diagnostics.status == RetrievalStatus.CONFIGURATION_ERROR
    assert result.diagnostics.message == "Embedding provider does not match the active vector profile."
    assert provider.calls == []
    assert store.search_calls == []


def test_model_mismatch_fails_before_embedding_or_search(tmp_path: Path) -> None:
    provider = MockEmbeddingProvider(provider="ollama", model="other-model", dimension=1024)
    store = MockVectorStore([vector_result("chunk0", 0.1)], dimension_counts={1024: 1})
    retriever = make_retriever(
        tmp_path,
        provider=provider,
        store=store,
        profile=EmbeddingProfile("ollama", "bge-m3:latest", 1024),
    )

    result = retriever.retrieve(RetrievalQuery("query"))

    assert result.diagnostics.status == RetrievalStatus.CONFIGURATION_ERROR
    assert result.diagnostics.message == "Embedding model does not match the active vector profile."
    assert provider.calls == []
    assert store.search_calls == []


def test_zero_profile_dimension_refreshes_from_active_collection_metadata_and_retrieves(tmp_path: Path) -> None:
    provider = LazyDimensionEmbeddingProvider(actual_dimension=1024)
    store = MockVectorStore([vector_result("chunk0", 0.1)], dimension_counts={1024: 1})
    retriever = make_retriever(
        tmp_path,
        provider=provider,
        store=store,
        profile=EmbeddingProfile("ollama", "bge-m3:latest", 0),
    )
    insert_chunk(retriever.database_path, "chunk0", "evidence")

    result = retriever.retrieve(RetrievalQuery("query"))

    assert result.diagnostics.status == RetrievalStatus.SUCCESS
    assert retriever.profile.dimension == 1024
    assert store.profile_updates[-1].dimension == 1024
    assert result.diagnostics.active_dimension == 1024
    assert result.diagnostics.active_collection_stored_dimension == 1024


def test_active_collection_query_returns_fetched_and_returned_results(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk0", 0.1)], dimension_counts={3: 1})
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk0", "evidence")

    result = retriever.retrieve(RetrievalQuery("query", top_k=1, fetch_k=1))

    assert result.diagnostics.status == RetrievalStatus.SUCCESS
    assert result.diagnostics.chroma_collection_count == 1
    assert result.diagnostics.raw_returned == 1
    assert result.diagnostics.fetched == 1
    assert result.diagnostics.returned == 1
    assert result.chunks


def test_dimension_warning_and_validation_profile_mismatch_are_consistent(tmp_path: Path) -> None:
    provider = MockEmbeddingProvider(provider="ollama", model="bge-m3:latest", dimension=768)
    retriever = make_retriever(
        tmp_path,
        provider=provider,
        store=MockVectorStore(dimension_counts={1024: 1}),
        profile=EmbeddingProfile("ollama", "bge-m3:latest", 1024),
    )

    result = retriever.retrieve(RetrievalQuery("query"))
    validation = RetrievalValidator(retriever.database_path, retriever.profile).validate(result)

    assert result.diagnostics.status == RetrievalStatus.CONFIGURATION_ERROR
    assert "Embedding dimension does not match the active vector profile." not in result.diagnostics.message
    assert "query_dimension=768" in result.diagnostics.message
    assert validation.profile_mismatches == []


def test_profile_mismatch_returns_sanitized_configuration_error(tmp_path: Path) -> None:
    provider = MockEmbeddingProvider(provider="other")
    retriever = make_retriever(tmp_path, provider=provider)

    result = retriever.retrieve(RetrievalQuery("query"))

    assert result.diagnostics.status == RetrievalStatus.CONFIGURATION_ERROR
    assert result.diagnostics.message == "Embedding provider does not match the active vector profile."


def test_sanitized_provider_and_vector_errors(tmp_path: Path) -> None:
    provider = MockEmbeddingProvider(fail=True)
    retriever = make_retriever(tmp_path, provider=provider)
    embed_result = retriever.retrieve(RetrievalQuery("query"))

    search_retriever = make_retriever(tmp_path, store=MockVectorStore(fail=True))
    search_result = search_retriever.retrieve(RetrievalQuery("query"))

    assert embed_result.diagnostics.message == "provider failed"
    assert search_result.diagnostics.message == "vector search failed"


def test_validator_behavior(tmp_path: Path) -> None:
    retriever = make_retriever(tmp_path)
    insert_chunk(retriever.database_path, "chunk0", "valid")
    result = RetrievalResult(
        RetrievalQuery("query"),
        (
            RetrievedChunk("missing", "missing-doc", "Missing", "missing-sec", "Missing", "section", "x", 2, -1.0, 1.2, {}),
            RetrievedChunk("chunk0", "doc", "doc.pdf", "section-doc", "Section", "section", "valid", 1, 0.1, 0.9, {}),
            RetrievedChunk("chunk0", "doc", "doc.pdf", "section-doc", "Section", "section", "valid", 3, 0.2, 0.8, {}),
        ),
        RetrievalDiagnostics(RetrievalStatus.SUCCESS, "ok", active_provider="other", active_model="mock-model", active_dimension=3),
    )

    report = RetrievalValidator(retriever.database_path, retriever.profile).validate(result)

    assert "missing" in report.missing_chunk_ids
    assert "missing-doc" in report.missing_documents
    assert "missing-sec" in report.missing_sections
    assert "missing" in report.score_range_errors
    assert "chunk0" in report.duplicate_results
    assert report.invalid_ranking_order
    assert "provider" in report.profile_mismatches


def test_retriever_depends_on_vector_store_abstraction(tmp_path: Path) -> None:
    store = MockVectorStore([vector_result("chunk0", 0.1)])
    retriever = make_retriever(tmp_path, store=store)
    insert_chunk(retriever.database_path, "chunk0", "evidence")

    result = retriever.retrieve(RetrievalQuery("query"))

    assert result.chunks[0].chunk_id == "chunk0"
    assert store.search_calls
