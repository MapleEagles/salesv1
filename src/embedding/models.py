from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from enum import Enum


class EmbeddingStatus(str, Enum):
    VALID = "valid"
    STALE = "stale"
    MISSING = "missing"


@dataclass(frozen=True)
class ChunkEmbedding:
    id: str
    chunk_id: str
    provider: str
    model_name: str
    embedding_dimension: int
    embedding: tuple[float, ...]
    content_hash: str
    created_at: str | None = None
    updated_at: str | None = None


@dataclass(frozen=True)
class EmbeddingBuildSummary:
    provider: str
    model_name: str
    requested_chunks: int
    embedded_chunks: int
    skipped_valid: int
    failed_chunks: int


@dataclass(frozen=True)
class DocumentEmbeddingStatus:
    document_id: str
    file_name: str
    chunk_count: int
    embedded: int
    missing: int
    stale: int


@dataclass(frozen=True)
class EmbeddingPreview:
    chunk_id: str
    chunk_title: str | None
    section_title: str | None
    page_range: str
    content_hash: str
    status: EmbeddingStatus
    provider: str | None
    model_name: str | None
    dimension: int | None
    created_at: str | None


def stable_embedding_id(chunk_id: str, provider: str, model_name: str, content_hash: str) -> str:
    payload = f"{chunk_id}|{provider}|{model_name}|{content_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def encode_embedding(values: tuple[float, ...] | list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def decode_embedding(blob: bytes) -> tuple[float, ...]:
    if len(blob) % 4 != 0:
        raise ValueError("Embedding blob length is not a multiple of 4.")
    return struct.unpack(f"<{len(blob) // 4}f", blob)
