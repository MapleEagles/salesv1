from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.vector_index.active_collection import ActiveCollectionProvider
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

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    def __init__(
        self,
        persist_directory: Path,
        profile: EmbeddingProfile,
        config: VectorIndexConfig | None = None,
        active_collection_provider: ActiveCollectionProvider | None = None,
    ) -> None:
        self.persist_directory = persist_directory
        self.profile = profile
        self.config = config or VectorIndexConfig()
        self._default_collection_name = build_collection_name(
            self.config.base_collection_name,
            profile.provider,
            profile.model,
            profile.dimension,
        )
        self.active_collection_provider = active_collection_provider

    @property
    def collection_name(self) -> str:
        if self.active_collection_provider:
            active_name = self.active_collection_provider.get_active_collection_name()
            if active_name:
                return active_name
        return self._default_collection_name

    @property
    def default_collection_name(self) -> str:
        return self._default_collection_name

    def update_profile(self, profile: EmbeddingProfile) -> None:
        self.profile = profile
        self._default_collection_name = build_collection_name(
            self.config.base_collection_name,
            profile.provider,
            profile.model,
            profile.dimension,
        )

    def initialize_active_collection_state(self) -> None:
        if self.active_collection_provider:
            self.active_collection_provider.initialize_legacy_active_collection(
                self.default_collection_name,
                self.collection_exists,
            )

    def create_index(self) -> None:
        self.create_collection(self.collection_name)

    def create_collection(self, collection_name: str) -> None:
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self._client().get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": self.config.distance_metric},
        )

    def delete_index(self) -> None:
        self.delete_collection(self.collection_name)

    def index_embeddings(self, records: list[VectorRecord], collection_name: str | None = None) -> int:
        if not records:
            return 0
        target = collection_name or self.collection_name
        logger.info("Chroma index_embeddings start: collection=%s count=%s", target, len(records))
        collection = self._collection(collection_name)
        collection.add(
            ids=[record.chunk_id for record in records],
            embeddings=[list(record.embedding) for record in records],
            metadatas=[self._metadata_for_record(record) for record in records],
        )
        logger.info("Chroma index_embeddings complete: collection=%s count=%s", target, len(records))
        return len(records)

    def delete_embeddings(self, chunk_ids: list[str], collection_name: str | None = None) -> int:
        if not chunk_ids:
            return 0
        target = collection_name or self.collection_name
        collection = self._collection(target)
        existing = set(self._metadata_by_chunk_id(target).keys())
        targets = [chunk_id for chunk_id in chunk_ids if chunk_id in existing]
        if targets:
            collection.delete(ids=targets)
        return len(targets)

    def update_embedding(self, record: VectorRecord, collection_name: str | None = None) -> None:
        target = collection_name or self.collection_name
        logger.info("Chroma update_embedding start: collection=%s chunk_id=%s", target, record.chunk_id)
        self._collection(collection_name).upsert(
            ids=[record.chunk_id],
            embeddings=[list(record.embedding)],
            metadatas=[self._metadata_for_record(record)],
        )
        logger.info("Chroma update_embedding complete: collection=%s chunk_id=%s", target, record.chunk_id)

    def search(self, embedding: tuple[float, ...], top_k: int) -> list[VectorSearchResult]:
        return self.search_collection(self.collection_name, embedding, top_k)

    def search_collection(self, collection_name: str, embedding: tuple[float, ...], top_k: int) -> list[VectorSearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not self.collection_exists(collection_name):
            raise VectorIndexNotReadyError("Active vector collection has not been built yet. Build or migrate the index first.")
        collection = self._client().get_collection(name=collection_name)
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
        return self.count_collection(self.collection_name)

    def count_collection(self, collection_name: str) -> int:
        if not self.collection_exists(collection_name):
            return 0
        return int(self._client().get_collection(name=collection_name).count())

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

    def list_collection_names(self) -> list[str]:
        try:
            collections = self._client().list_collections()
        except AttributeError:
            return []
        names: list[str] = []
        for collection in collections:
            name = getattr(collection, "name", None)
            if name is None:
                name = str(collection)
            names.append(str(name))
        return sorted(names)

    def _client(self) -> Any:
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError as exc:
            raise RuntimeError("chromadb is required for ChromaVectorStore.") from exc
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        local_settings = Settings(
            chroma_api_impl="chromadb.api.rust.RustBindingsAPI",
            chroma_server_host=None,
            chroma_server_http_port=None,
            is_persistent=True,
            persist_directory=str(self.persist_directory),
        )
        return chromadb.PersistentClient(path=str(self.persist_directory), settings=local_settings)

    def _collection(self, collection_name: str | None = None) -> Any:
        return self._client().get_or_create_collection(
            name=collection_name or self.collection_name,
            metadata={"hnsw:space": self.config.distance_metric},
        )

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
