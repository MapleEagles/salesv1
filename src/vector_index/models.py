from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


VectorMetadataValue = str | int | float | bool
VectorMetadata = dict[str, VectorMetadataValue]


class VectorSyncState(str, Enum):
    INDEXED = "indexed"
    MISSING = "missing"
    STALE = "stale"


class VectorIndexNotReadyError(RuntimeError):
    pass


@dataclass(frozen=True)
class EmbeddingProfile:
    provider: str
    model: str
    dimension: int


@dataclass(frozen=True)
class VectorRecord:
    chunk_id: str
    embedding: tuple[float, ...]
    provider: str
    model: str
    content_hash: str
    metadata: VectorMetadata


@dataclass(frozen=True)
class VectorSearchResult:
    chunk_id: str
    score: float
    metadata: VectorMetadata
    raw_distance: float | None = None


@dataclass(frozen=True)
class VectorIndexStatistics:
    collection_name: str
    total_vectors: int
    provider_counts: dict[str, int]
    model_counts: dict[str, int]
    dimension_counts: dict[int, int]
    metadata_by_chunk_id: dict[str, VectorMetadata]


@dataclass(frozen=True)
class VectorIndexSyncStatus:
    base_collection_name: str
    collection_name: str
    provider: str
    model: str
    dimension: int
    distance_metric: str
    persistence_path: str
    total_embeddings: int
    indexed: int
    missing: int
    stale: int
    orphan: int


@dataclass(frozen=True)
class VectorIndexBuildSummary:
    collection_name: str
    total_embeddings: int
    indexed: int
    skipped_valid: int
    reindexed_stale: int
    deleted_orphans: int
    failed: int


@dataclass(frozen=True)
class LegacyCollectionStatus:
    legacy_collection_name: str
    active_collection_name: str
    detected: bool
    profile_complete: bool
    profile_matches_active: bool
    migration_verified: bool
    blocked_reason: str | None
    source_count: int
    destination_count: int


@dataclass(frozen=True)
class VectorValidationReport:
    duplicate_vectors: list[str]
    missing_vectors: list[str]
    dimension_mismatches: list[str]
    orphan_vectors: list[str]
    provider_mismatches: list[str]
    model_mismatches: list[str]
    collection_identity_mismatches: list[str]

    @property
    def is_valid(self) -> bool:
        return not (
            self.duplicate_vectors
            or self.missing_vectors
            or self.dimension_mismatches
            or self.orphan_vectors
            or self.provider_mismatches
            or self.model_mismatches
            or self.collection_identity_mismatches
        )
