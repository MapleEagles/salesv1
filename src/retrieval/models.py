from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.vector_index.models import VectorMetadata


DEFAULT_TITLE_WEIGHT = 0.20
"""Default selected from the measured five-case retrieval evaluation in Phase 7.2C."""


class RetrievalStatus(str, Enum):
    SUCCESS = "success"
    EMPTY_QUERY = "empty_query"
    NOT_READY = "not_ready"
    CONFIGURATION_ERROR = "configuration_error"
    EMBEDDING_ERROR = "embedding_error"
    SEARCH_ERROR = "search_error"
    NO_RESULTS = "no_results"


@dataclass(frozen=True)
class RetrievalQuery:
    text: str
    top_k: int = 5
    fetch_k: int = 20
    minimum_similarity: float = 0.0
    document_ids: tuple[str, ...] = ()
    section_ids: tuple[str, ...] = ()
    chunk_types: tuple[str, ...] = ()
    include_neighbors: bool = False
    title_weight: float = DEFAULT_TITLE_WEIGHT


@dataclass(frozen=True)
class RetrievedNeighbor:
    chunk_id: str
    text: str
    direction: str
    document_id: str
    section_id: str
    chunk_type: str
    metadata: VectorMetadata


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    document_title: str
    section_id: str
    section_title: str
    chunk_type: str
    text: str
    rank: int
    raw_distance: float
    similarity_score: float
    metadata: VectorMetadata
    vector_score: float | None = None
    title_score: float = 0.0
    final_score: float | None = None
    neighbors: tuple[RetrievedNeighbor, ...] = ()


@dataclass(frozen=True)
class RetrievalDiagnostics:
    status: RetrievalStatus
    message: str
    query_embedding_dimension: int | None = None
    active_provider: str | None = None
    active_model: str | None = None
    active_dimension: int | None = None
    active_collection_name: str | None = None
    provider_dimension_before_embed: int | None = None
    active_collection_stored_dimension: int | None = None
    chroma_collection_count: int | None = None
    raw_returned: int = 0
    fetched: int = 0
    after_filters: int = 0
    after_deduplication: int = 0
    before_section_deduplication: int = 0
    section_duplicates_removed: int = 0
    unique_sections: int = 0
    returned: int = 0
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievalResult:
    query: RetrievalQuery
    chunks: tuple[RetrievedChunk, ...]
    diagnostics: RetrievalDiagnostics


@dataclass(frozen=True)
class RetrievalValidationReport:
    missing_chunk_ids: list[str]
    missing_documents: list[str]
    missing_sections: list[str]
    score_range_errors: list[str]
    duplicate_results: list[str]
    invalid_ranking_order: list[str]
    profile_mismatches: list[str]

    @property
    def is_valid(self) -> bool:
        return not (
            self.missing_chunk_ids
            or self.missing_documents
            or self.missing_sections
            or self.score_range_errors
            or self.duplicate_results
            or self.invalid_ranking_order
            or self.profile_mismatches
        )
