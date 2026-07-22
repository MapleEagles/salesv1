from __future__ import annotations

from pathlib import Path
from typing import Any

from src.vector_index.config import VectorIndexConfig, build_collection_name
from src.vector_index.models import (
    EmbeddingProfile,
    VectorIndexNotReadyError,
    VectorIndexStatistics,
    VectorMetadata,
    VectorRecord,
    VectorSearchResult,
)
from src.vector_index.vector_store import normalize_metadata, vector_fingerprint


class ChromaVectorStore:
    def __init__(
        self,
        persist_directory: Path,
        profile: EmbeddingProfile,
        config: VectorIndexConfig | None = None,
    ) -> None:
        self.persist_directory = persist_directory
        self.profile = profile
        self.config = config or VectorIndexConfig()
        self._collection_name = build_collection_name(
            self.config.base_collection_name,
            profile.provider,
            profile.model,
            profile.dimension,
        )

    @property
    def collection_name(self) -> str:
        return self._collection_name

    def create_index(self) -> None:
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self._client().get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": self.config.distance_metric},
        )

    def delete_index(self) -> None:
        self.delete_collection(self.collection_name)

    def index_embeddings(self, records: list[VectorRecord]) -> int:
        if not records:
            return 0
        collection = self._collection()
        collection.add(
            ids=[record.chunk_id for record in records],
            embeddings=[list(record.embedding) for record in records],
            metadatas=[self._metadata_for_record(record) for record in records],
        )
        return len(records)

    def delete_embeddings(self, chunk_ids: list[str]) -> int:
        if not chunk_ids:
            return 0
        collection = self._collection()
        existing = set(self._metadata_by_chunk_id(self.collection_name).keys())
        targets = [chunk_id for chunk_id in chunk_ids if chunk_id in existing]
        if targets:
            collection.delete(ids=targets)
        return len(targets)

    def update_embedding(self, record: VectorRecord) -> None:
        self._collection().upsert(
            ids=[record.chunk_id],
            embeddings=[list(record.embedding)],
            metadatas=[self._metadata_for_record(record)],
        )

    def search(self, embedding: tuple[float, ...], top_k: int) -> list[VectorSearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not self.collection_exists():
            raise VectorIndexNotReadyError("Active vector collection has not been built yet. Build or migrate the index first.")
        collection = self._client().get_collection(name=self.collection_name)
        result = collection.query(
            query_embeddings=[list(embedding)],
            n_results=top_k,
            include=["metadatas", "distances"],
        )
        ids = result.get("ids", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        return [
            VectorSearchResult(
                chunk_id=chunk_id,
                score=1.0 / (1.0 + float(distance)),
                metadata=dict(metadata or {}),
                raw_distance=float(distance),
            )
            for chunk_id, metadata, distance in zip(ids, metadatas, distances)
        ]

    def count(self) -> int:
        if not self.collection_exists():
            return 0
        return int(self._client().get_collection(name=self.collection_name).count())

    def statistics(self) -> VectorIndexStatistics:
        return self.statistics_for_collection(self.collection_name)

    def collection_exists(self, collection_name: str | None = None) -> bool:
        target = collection_name or self.collection_name
        try:
            self._client().get_collection(name=target)
            return True
        except Exception as exc:
            if self._is_not_found_error(exc):
                return False
            raise

    def statistics_for_collection(self, collection_name: str) -> VectorIndexStatistics:
        metadata_by_chunk_id = self._metadata_by_chunk_id(collection_name)
        provider_counts: dict[str, int] = {}
        model_counts: dict[str, int] = {}
        dimension_counts: dict[int, int] = {}
        for metadata in metadata_by_chunk_id.values():
            provider = str(metadata.get("provider", ""))
            model = str(metadata.get("model", ""))
            dimension = int(metadata.get("dimension", 0))
            provider_counts[provider] = provider_counts.get(provider, 0) + 1
            model_counts[model] = model_counts.get(model, 0) + 1
            dimension_counts[dimension] = dimension_counts.get(dimension, 0) + 1
        return VectorIndexStatistics(
            collection_name=collection_name,
            total_vectors=len(metadata_by_chunk_id),
            provider_counts=provider_counts,
            model_counts=model_counts,
            dimension_counts=dimension_counts,
            metadata_by_chunk_id=metadata_by_chunk_id,
        )

    def delete_collection(self, collection_name: str) -> None:
        try:
            self._client().delete_collection(name=collection_name)
        except Exception as exc:
            if self._is_not_found_error(exc):
                return
            raise

    def _client(self) -> Any:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("chromadb is required for ChromaVectorStore.") from exc
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(path=str(self.persist_directory))

    def _collection(self) -> Any:
        return self._client().get_or_create_collection(name=self.collection_name)

    def _metadata_for_record(self, record: VectorRecord) -> VectorMetadata:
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
        return normalize_metadata(metadata)

    def _metadata_by_chunk_id(self, collection_name: str) -> dict[str, VectorMetadata]:
        if not self.collection_exists(collection_name):
            return {}
        collection = self._client().get_collection(name=collection_name)
        result = collection.get(include=["metadatas"])
        ids = result.get("ids", [])
        metadatas = result.get("metadatas", [])
        return {chunk_id: dict(metadata or {}) for chunk_id, metadata in zip(ids, metadatas)}

    def _is_not_found_error(self, exc: BaseException) -> bool:
        if isinstance(exc, ValueError):
            return True
        try:
            from chromadb.errors import NotFoundError
        except ImportError:
            not_found_error: type[BaseException] | None = None
        else:
            not_found_error = NotFoundError
        if not_found_error is not None and isinstance(exc, not_found_error):
            return True
        status = str(getattr(exc, "status", "") or getattr(exc, "status_code", "")).lower()
        code = str(getattr(exc, "code", "")).lower()
        message = str(exc).lower()
        return status in {"404", "not_found", "not found"} or code in {"404", "not_found", "not found"} or "does not exist" in message
