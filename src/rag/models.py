from __future__ import annotations

from dataclasses import dataclass

from src.generation.models import (
    DEFAULT_MAX_CONTEXT_CHARACTERS,
    DEFAULT_MAX_EVIDENCE_ITEMS,
    GroundedAnswer,
    PromptBuildResult,
)
from src.retrieval.models import DEFAULT_TITLE_WEIGHT, RetrievalResult


@dataclass(frozen=True)
class RAGRequest:
    query: str
    top_k: int = 5
    fetch_k: int = 20
    minimum_similarity: float = 0.0
    title_weight: float = DEFAULT_TITLE_WEIGHT
    max_evidence_items: int = DEFAULT_MAX_EVIDENCE_ITEMS
    max_context_characters: int = DEFAULT_MAX_CONTEXT_CHARACTERS
    language: str | None = None
    model: str | None = None
    temperature: float = 0.1
    max_output_tokens: int = 1200
    validate_citations: bool = True

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise ValueError("query must not be blank.")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if self.fetch_k < self.top_k:
            raise ValueError("fetch_k must be greater than or equal to top_k.")
        if self.max_evidence_items < 1:
            raise ValueError("max_evidence_items must be at least 1.")
        if self.max_context_characters <= 0:
            raise ValueError("max_context_characters must be greater than 0.")
        if self.title_weight < 0.0 or self.title_weight > 0.30:
            raise ValueError("title_weight must be between 0.00 and 0.30.")
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be greater than 0.")
        if self.model is not None and not self.model.strip():
            raise ValueError("model must not be blank.")


@dataclass(frozen=True)
class RAGDiagnostics:
    retrieval_result_count: int
    included_evidence_count: int
    excluded_evidence_count: int
    context_character_count: int
    cited_evidence_count: int
    unsupported_citation_count: int
    insufficient_evidence: bool


@dataclass(frozen=True)
class RAGResult:
    query: str
    answer: GroundedAnswer
    prompt: PromptBuildResult
    retrieval_results: list[RetrievalResult]
    diagnostics: RAGDiagnostics
