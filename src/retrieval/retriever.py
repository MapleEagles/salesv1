from __future__ import annotations

import logging
import sqlite3
from dataclasses import replace
from pathlib import Path

from src.database import connect_database, initialize_database
from src.embedding.config import MISSING_OPENAI_API_KEY_MESSAGE, resolve_openai_api_key
from src.embedding.dimensions import latest_embedding_dimension
from src.embedding.embedding_provider import EmbeddingProvider
from src.retrieval.filters import deduplicate_chunks, deduplicate_sections, passes_filters
from src.retrieval.models import (
    RetrievalDiagnostics,
    RetrievalQuery,
    RetrievalResult,
    RetrievalStatus,
    RetrievedChunk,
    RetrievedNeighbor,
)
from src.retrieval.title_scoring import title_similarity
from src.vector_index.config import VectorIndexConfig
from src.vector_index.models import EmbeddingProfile, VectorIndexNotReadyError, VectorSearchResult
from src.vector_index.vector_store import VectorStore

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(
        self,
        database_path: Path,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        profile: EmbeddingProfile,
        config: VectorIndexConfig,
    ) -> None:
        self.database_path = database_path
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.profile = profile
        self.config = config

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        initialize_database(self.database_path)
        cleaned_query = query.text.strip()
        if not cleaned_query:
            return self._empty_result(query, RetrievalStatus.EMPTY_QUERY, "Enter a query before retrieving evidence.")
        if query.top_k < 1 or query.fetch_k < 1:
            return self._empty_result(query, RetrievalStatus.CONFIGURATION_ERROR, "top_k and fetch_k must be at least 1.")
        if query.title_weight < 0 or query.title_weight > 0.3:
            return self._empty_result(query, RetrievalStatus.CONFIGURATION_ERROR, "title_weight must be between 0.00 and 0.30.")
        if not self.vector_store.collection_exists():
            return self._empty_result(query, RetrievalStatus.NOT_READY, "Active vector collection has not been built yet. Build or migrate the index first.")
        collection_name = self._active_collection_name()
        collection_stored_dimension = self._active_collection_stored_dimension(collection_name)
        collection_count = self._collection_count()
        provider_dimension_before_embed = self._provider_dimension()
        profile_error = self._pre_embedding_profile_error()
        if profile_error:
            return self._empty_result(
                query,
                RetrievalStatus.CONFIGURATION_ERROR,
                profile_error,
                active_collection_name=collection_name,
                provider_dimension_before_embed=provider_dimension_before_embed,
                active_collection_stored_dimension=collection_stored_dimension,
                chroma_collection_count=collection_count,
            )
        if self.embedding_provider.provider_name() == "openai" and not resolve_openai_api_key().configured:
            return self._empty_result(
                query,
                RetrievalStatus.CONFIGURATION_ERROR,
                MISSING_OPENAI_API_KEY_MESSAGE,
                active_collection_name=collection_name,
                provider_dimension_before_embed=provider_dimension_before_embed,
                active_collection_stored_dimension=collection_stored_dimension,
                chroma_collection_count=collection_count,
            )

        try:
            query_embedding = self.embedding_provider.embed(cleaned_query)
        except RuntimeError as exc:
            return self._empty_result(
                query,
                RetrievalStatus.EMBEDDING_ERROR,
                _sanitized_error(exc),
                active_collection_name=collection_name,
                provider_dimension_before_embed=provider_dimension_before_embed,
                active_collection_stored_dimension=collection_stored_dimension,
                chroma_collection_count=collection_count,
            )
        query_dimension = len(query_embedding)
        self._refresh_profile_dimension_if_needed(collection_stored_dimension, query_dimension)
        active_dimension = self.profile.dimension
        logger.info(
            "Retrieval query profile: collection=%s provider=%s model=%s provider_dimension_before_embed=%s query_dimension=%s active_dimension=%s stored_dimension=%s collection_count=%s",
            collection_name,
            self.profile.provider,
            self.profile.model,
            provider_dimension_before_embed,
            query_dimension,
            active_dimension,
            collection_stored_dimension,
            collection_count,
        )
        if query_dimension != active_dimension:
            return self._empty_result(
                query,
                RetrievalStatus.CONFIGURATION_ERROR,
                (
                    "Query embedding dimension does not match active vector profile "
                    f"(provider={self.profile.provider}, model={self.profile.model}, "
                    f"query_dimension={query_dimension}, active_profile_dimension={active_dimension}, "
                    f"active_collection={collection_name})."
                ),
                query_embedding_dimension=query_dimension,
                active_collection_name=collection_name,
                provider_dimension_before_embed=provider_dimension_before_embed,
                active_collection_stored_dimension=collection_stored_dimension,
                chroma_collection_count=collection_count,
            )

        try:
            raw_results = self.vector_store.search(query_embedding, max(query.fetch_k, query.top_k))
        except VectorIndexNotReadyError as exc:
            return self._empty_result(
                query,
                RetrievalStatus.NOT_READY,
                str(exc),
                query_embedding_dimension=query_dimension,
                active_collection_name=collection_name,
                provider_dimension_before_embed=provider_dimension_before_embed,
                active_collection_stored_dimension=collection_stored_dimension,
                chroma_collection_count=collection_count,
            )
        except RuntimeError as exc:
            return self._empty_result(
                query,
                RetrievalStatus.SEARCH_ERROR,
                _sanitized_error(exc),
                query_embedding_dimension=query_dimension,
                active_collection_name=collection_name,
                provider_dimension_before_embed=provider_dimension_before_embed,
                active_collection_stored_dimension=collection_stored_dimension,
                chroma_collection_count=collection_count,
            )
        logger.info(
            "Retrieval Chroma search complete: collection=%s raw_returned=%s",
            collection_name,
            len(raw_results),
        )

        chunks = self._chunks_from_search_results(raw_results)
        filtered = [chunk for chunk in chunks if passes_filters(chunk, query)]
        scored = self._score_titles(filtered, cleaned_query, query.title_weight)
        if query.title_weight == 0:
            ordered = sorted(scored, key=lambda item: (-item.similarity_score, item.document_id, item.section_id, item.chunk_id))
        else:
            indexed = list(enumerate(scored))
            ordered = [
                chunk
                for _, chunk in sorted(
                    indexed,
                    key=lambda item: (-(item[1].final_score if item[1].final_score is not None else item[1].similarity_score), item[0]),
                )
            ]
        deduplicated = deduplicate_chunks(ordered)
        before_section_deduplication = len(deduplicated)
        section_deduplicated = deduplicate_sections(deduplicated)
        section_duplicates_removed = before_section_deduplication - len(section_deduplicated)
        selected = section_deduplicated[: query.top_k]
        if query.include_neighbors:
            selected = [replace(chunk, neighbors=self._neighbors_for_chunk(chunk)) for chunk in selected]
        ranked = tuple(replace(chunk, rank=index + 1) for index, chunk in enumerate(selected))
        status = RetrievalStatus.SUCCESS if ranked else RetrievalStatus.NO_RESULTS
        message = "Retrieved evidence chunks." if ranked else "No matching chunks found."
        return RetrievalResult(
            query=query,
            chunks=ranked,
            diagnostics=RetrievalDiagnostics(
                status=status,
                message=message,
                query_embedding_dimension=len(query_embedding),
                active_provider=self.profile.provider,
                active_model=self.profile.model,
                active_dimension=self.profile.dimension,
                active_collection_name=collection_name,
                provider_dimension_before_embed=provider_dimension_before_embed,
                active_collection_stored_dimension=collection_stored_dimension,
                chroma_collection_count=collection_count,
                raw_returned=len(raw_results),
                fetched=len(raw_results),
                after_filters=len(filtered),
                after_deduplication=len(deduplicated),
                before_section_deduplication=before_section_deduplication,
                section_duplicates_removed=section_duplicates_removed,
                unique_sections=len(section_deduplicated),
                returned=len(ranked),
            ),
        )

    def _chunks_from_search_results(self, results: list[VectorSearchResult]) -> list[RetrievedChunk]:
        rows = self._chunk_rows_by_id([result.chunk_id for result in results])
        chunks: list[RetrievedChunk] = []
        for result in results:
            row = rows.get(result.chunk_id)
            if row is None:
                continue
            raw_distance = result.raw_distance if result.raw_distance is not None else similarity_to_distance(result.score)
            similarity = distance_to_similarity(raw_distance, self.config.distance_metric)
            chunks.append(
                RetrievedChunk(
                    chunk_id=row["chunk_id"],
                    document_id=row["document_id"],
                    document_title=row["document_title"],
                    section_id=row["section_id"],
                    section_title=row["section_title"] or "",
                    chunk_type=row["chunk_type"],
                    text=row["content"],
                    rank=0,
                    raw_distance=raw_distance,
                    similarity_score=similarity,
                    metadata=dict(result.metadata),
                    vector_score=similarity,
                    title_score=0.0,
                    final_score=similarity,
                )
            )
        return chunks

    def _score_titles(
        self,
        chunks: list[RetrievedChunk],
        query_text: str,
        title_weight: float,
    ) -> list[RetrievedChunk]:
        scored: list[RetrievedChunk] = []
        for chunk in chunks:
            vector_score = chunk.similarity_score
            title_score = title_similarity(query_text, chunk.section_title)
            final_score = (1 - title_weight) * vector_score + title_weight * title_score
            scored.append(
                replace(
                    chunk,
                    vector_score=vector_score,
                    title_score=title_score,
                    final_score=final_score,
                    similarity_score=final_score,
                )
            )
        return scored

    def _chunk_rows_by_id(self, chunk_ids: list[str]) -> dict[str, sqlite3.Row]:
        if not chunk_ids:
            return {}
        placeholders = ", ".join("?" for _ in chunk_ids)
        with connect_database(self.database_path) as connection:
            rows = connection.execute(
                f"""
                SELECT
                    k.id AS chunk_id,
                    k.document_id,
                    d.file_name AS document_title,
                    k.section_id,
                    s.title AS section_title,
                    k.chunk_type,
                    k.content,
                    k.chunk_order,
                    k.start_page,
                    k.end_page
                FROM knowledge_chunks k
                JOIN documents d ON d.id = k.document_id
                LEFT JOIN document_sections s ON s.id = k.section_id
                WHERE k.id IN ({placeholders})
                """,
                chunk_ids,
            ).fetchall()
        return {row["chunk_id"]: row for row in rows}

    def _neighbors_for_chunk(self, chunk: RetrievedChunk) -> tuple[RetrievedNeighbor, ...]:
        with connect_database(self.database_path) as connection:
            row = connection.execute("SELECT document_id, chunk_order FROM knowledge_chunks WHERE id = ?", (chunk.chunk_id,)).fetchone()
            if row is None:
                return ()
            neighbors = connection.execute(
                """
                SELECT id, document_id, section_id, chunk_type, content, chunk_order
                FROM knowledge_chunks
                WHERE document_id = ? AND chunk_order IN (?, ?)
                ORDER BY chunk_order
                """,
                (row["document_id"], row["chunk_order"] - 1, row["chunk_order"] + 1),
            ).fetchall()
        output: list[RetrievedNeighbor] = []
        for neighbor in neighbors:
            direction = "previous" if neighbor["chunk_order"] < row["chunk_order"] else "next"
            output.append(
                RetrievedNeighbor(
                    chunk_id=neighbor["id"],
                    text=neighbor["content"],
                    direction=direction,
                    document_id=neighbor["document_id"],
                    section_id=neighbor["section_id"],
                    chunk_type=neighbor["chunk_type"],
                    metadata={},
                )
            )
        return tuple(output)

    def _pre_embedding_profile_error(self) -> str | None:
        if self.embedding_provider.provider_name() != self.profile.provider:
            return "Embedding provider does not match the active vector profile."
        if self.embedding_provider.model_name() != self.profile.model:
            return "Embedding model does not match the active vector profile."
        return None

    def _refresh_profile_dimension_if_needed(self, collection_stored_dimension: int | None, query_dimension: int) -> None:
        if self.profile.dimension > 0:
            return
        refreshed_dimension = collection_stored_dimension or latest_embedding_dimension(
            self.database_path,
            self.profile.provider,
            self.profile.model,
        ) or query_dimension
        self.profile = EmbeddingProfile(
            provider=self.profile.provider,
            model=self.profile.model,
            dimension=refreshed_dimension,
        )
        update_store_profile = getattr(self.vector_store, "update_profile", None)
        if callable(update_store_profile):
            update_store_profile(self.profile)
        logger.info(
            "Retrieval profile dimension refreshed: provider=%s model=%s dimension=%s",
            self.profile.provider,
            self.profile.model,
            self.profile.dimension,
        )

    def _provider_dimension(self) -> int | None:
        try:
            return int(self.embedding_provider.dimension())
        except (TypeError, ValueError, RuntimeError):
            return None

    def _active_collection_name(self) -> str:
        return str(getattr(self.vector_store, "collection_name", ""))

    def _collection_count(self) -> int | None:
        try:
            return int(self.vector_store.count())
        except (TypeError, ValueError, RuntimeError):
            return None

    def _active_collection_stored_dimension(self, collection_name: str) -> int | None:
        try:
            statistics = self.vector_store.statistics_for_collection(collection_name)
        except (AttributeError, RuntimeError):
            try:
                statistics = self.vector_store.statistics()
            except RuntimeError:
                return None
        if len(statistics.dimension_counts) == 1:
            return next(iter(statistics.dimension_counts))
        return None

    def _empty_result(
        self,
        query: RetrievalQuery,
        status: RetrievalStatus,
        message: str,
        query_embedding_dimension: int | None = None,
        active_collection_name: str | None = None,
        provider_dimension_before_embed: int | None = None,
        active_collection_stored_dimension: int | None = None,
        chroma_collection_count: int | None = None,
    ) -> RetrievalResult:
        return RetrievalResult(
            query=query,
            chunks=(),
            diagnostics=RetrievalDiagnostics(
                status=status,
                message=message,
                query_embedding_dimension=query_embedding_dimension,
                active_provider=self.profile.provider,
                active_model=self.profile.model,
                active_dimension=self.profile.dimension,
                active_collection_name=active_collection_name or self._active_collection_name(),
                provider_dimension_before_embed=provider_dimension_before_embed,
                active_collection_stored_dimension=active_collection_stored_dimension,
                chroma_collection_count=chroma_collection_count,
            ),
        )


def distance_to_similarity(distance: float, metric: str) -> float:
    # Chroma returns distances; this monotonic conversion keeps lower distance as higher similarity.
    return 1.0 / (1.0 + max(distance, 0.0))


def similarity_to_distance(similarity: float) -> float:
    if similarity <= 0:
        return float("inf")
    return max((1.0 / similarity) - 1.0, 0.0)


def _sanitized_error(exc: RuntimeError) -> str:
    message = str(exc).strip()
    return message.splitlines()[0] if message else "Retrieval failed."
