from __future__ import annotations

from dataclasses import dataclass, field

ChatMetadataValue = str | int | float | bool | None | dict[str, object] | list[object]


@dataclass(frozen=True)
class ChatConversation:
    id: str
    title: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class StoredChatMessage:
    id: str
    conversation_id: str
    role: str
    content: str
    sequence_number: int
    metadata: dict[str, object]
    created_at: str
    malformed_metadata: bool = False


@dataclass(frozen=True)
class ChatSourceSummary:
    evidence_id: str
    source_name: str
    document_id: str
    section_id: str
    chunk_id: str
    section_title: str
    pages: str
    category: str
    final_score: float | None
    vector_score: float | None
    title_score: float | None
    excerpt: str


@dataclass(frozen=True)
class ChatAnswerDisplay:
    answer_text: str
    cited_evidence_ids: tuple[str, ...]
    unsupported_citation_ids: tuple[str, ...]
    insufficient_evidence: bool
    model: str
    finish_reason: str | None
    sources: tuple[ChatSourceSummary, ...]
    retrieval_result_count: int
    included_evidence_count: int
    context_character_count: int
    template_metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ChatErrorDisplay:
    message: str


@dataclass(frozen=True)
class ChatWorkspaceMessage:
    role: str
    content: str
    timestamp: str
    request: str | None = None
    answer: ChatAnswerDisplay | None = None
    error: ChatErrorDisplay | None = None
    metadata: dict[str, str | int | float | bool | None] = field(default_factory=dict)


@dataclass(frozen=True)
class ChatWorkspaceReadiness:
    can_submit: bool
    messages: tuple[str, ...]
