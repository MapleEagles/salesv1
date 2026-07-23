from __future__ import annotations

import hashlib
import struct
from typing import Protocol

from src.vector_index.models import (
    VectorIndexStatistics,
    VectorMetadata,
    VectorRecord,
    VectorSearchResult,
)


class VectorStore(Protocol):
    @property
    def collection_name(self) -> str:
        ...

    def create_index(self) -> None:
        ...

    def delete_index(self) -> None:
        ...

    def index_embeddings(self, records: list[VectorRecord], collection_name: str | None = None) -> int:
        ...

    def delete_embeddings(self, chunk_ids: list[str], collection_name: str | None = None) -> int:
        ...

    def update_embedding(self, record: VectorRecord, collection_name: str | None = None) -> None:
        ...

    def search(self, embedding: tuple[float, ...], top_k: int) -> list[VectorSearchResult]:
        ...

    def count(self) -> int:
        ...

    def statistics(self) -> VectorIndexStatistics:
        ...

    def collection_exists(self, collection_name: str | None = None) -> bool:
        ...

    def statistics_for_collection(self, collection_name: str) -> VectorIndexStatistics:
        ...

    def delete_collection(self, collection_name: str) -> None:
        ...

    def create_collection(self, collection_name: str) -> None:
        ...

    def count_collection(self, collection_name: str) -> int:
        ...

    def search_collection(self, collection_name: str, embedding: tuple[float, ...], top_k: int) -> list[VectorSearchResult]:
        ...

    def list_collection_names(self) -> list[str]:
        ...


def normalize_metadata(metadata: VectorMetadata) -> VectorMetadata:
    normalized: VectorMetadata = {}
    for key, value in metadata.items():
        if value is None:
            continue
        normalized[key] = value
    return normalized


def vector_fingerprint(embedding: tuple[float, ...]) -> str:
    payload = struct.pack(f"<{len(embedding)}f", *embedding)
    return hashlib.sha256(payload).hexdigest()
