from __future__ import annotations

from dataclasses import dataclass


DEFAULT_MAX_EVIDENCE_ITEMS = 5
DEFAULT_MAX_CONTEXT_CHARACTERS = 12000
TRUNCATION_MARKER = "[content truncated]"


@dataclass(frozen=True)
class GroundedEvidence:
    evidence_id: str
    section_title: str
    content: str
    source_name: str
    document_id: str
    section_id: str
    chunk_id: str
    final_score: float | None = None


@dataclass(frozen=True)
class ExcludedEvidence:
    evidence: GroundedEvidence
    reason: str


@dataclass(frozen=True)
class PromptBuildRequest:
    query: str
    evidence: tuple[GroundedEvidence, ...]
    max_evidence_items: int = DEFAULT_MAX_EVIDENCE_ITEMS
    max_context_characters: int = DEFAULT_MAX_CONTEXT_CHARACTERS
    language: str | None = None


@dataclass(frozen=True)
class PromptBuildResult:
    system_prompt: str
    user_prompt: str
    included_evidence: tuple[GroundedEvidence, ...]
    excluded_evidence: tuple[ExcludedEvidence, ...]
    context_character_count: int


@dataclass(frozen=True)
class GenerationUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class GroundedAnswer:
    answer_text: str
    cited_evidence_ids: list[str]
    available_evidence_ids: list[str]
    unsupported_citation_ids: list[str]
    insufficient_evidence: bool
    model: str
    finish_reason: str | None = None
    usage: GenerationUsage | None = None
    raw_response_id: str | None = None


@dataclass(frozen=True)
class AnswerGenerationRequest:
    prompt: PromptBuildResult
    model: str | None = None
    temperature: float = 0.1
    max_output_tokens: int = 1200
    validate_citations: bool = True
