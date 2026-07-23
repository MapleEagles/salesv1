from __future__ import annotations

import re
from pathlib import PurePath

from src.chat.models import ChatAnswerDisplay, ChatSourceSummary
from src.rag.models import RAGResult
from src.retrieval.models import RetrievedChunk


DEFAULT_CHAT_EXCERPT_LIMIT = 700


def build_chat_answer_display(result: RAGResult, excerpt_limit: int = DEFAULT_CHAT_EXCERPT_LIMIT) -> ChatAnswerDisplay:
    """Convert a RAG result into Streamlit-friendly display data without changing RAG semantics."""
    retrieval_chunks = {
        chunk.chunk_id: chunk
        for retrieval_result in result.retrieval_results
        for chunk in retrieval_result.chunks
    }
    cited_ids = tuple(result.answer.cited_evidence_ids)
    unsupported = set(result.answer.unsupported_citation_ids)
    source_summaries: list[ChatSourceSummary] = []

    for evidence in result.prompt.included_evidence:
        if evidence.evidence_id not in cited_ids or evidence.evidence_id in unsupported:
            continue
        chunk = retrieval_chunks.get(evidence.chunk_id)
        source_summaries.append(_source_summary_from_evidence(result, evidence.evidence_id, evidence.chunk_id, chunk, excerpt_limit))

    return ChatAnswerDisplay(
        answer_text=result.answer.answer_text,
        cited_evidence_ids=cited_ids,
        unsupported_citation_ids=tuple(result.answer.unsupported_citation_ids),
        insufficient_evidence=result.answer.insufficient_evidence,
        model=result.answer.model,
        finish_reason=result.answer.finish_reason,
        sources=tuple(source_summaries),
        retrieval_result_count=result.diagnostics.retrieval_result_count,
        included_evidence_count=result.diagnostics.included_evidence_count,
        context_character_count=result.diagnostics.context_character_count,
    )


def _source_summary_from_evidence(
    result: RAGResult,
    evidence_id: str,
    chunk_id: str,
    chunk: RetrievedChunk | None,
    excerpt_limit: int,
) -> ChatSourceSummary:
    evidence = next(item for item in result.prompt.included_evidence if item.evidence_id == evidence_id and item.chunk_id == chunk_id)
    metadata = dict(chunk.metadata) if chunk else {}
    return ChatSourceSummary(
        evidence_id=evidence.evidence_id,
        source_name=public_source_name(evidence.source_name or metadata.get("file_name") or metadata.get("source_name") or ""),
        document_id=evidence.document_id,
        section_id=evidence.section_id,
        chunk_id=evidence.chunk_id,
        section_title=evidence.section_title,
        pages=metadata_pages(metadata),
        category=str(metadata.get("category") or metadata.get("document_category") or ""),
        final_score=evidence.final_score,
        vector_score=chunk.vector_score if chunk else None,
        title_score=chunk.title_score if chunk else None,
        excerpt=excerpt_text(evidence.content, excerpt_limit),
    )


def public_source_name(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return "Unknown source"
    normalized = text.replace("\\", "/")
    if "/" in normalized or re.match(r"^[A-Za-z]:/", normalized):
        return PurePath(normalized).name or "Unknown source"
    return text


def metadata_pages(metadata: dict[str, object]) -> str:
    for key in ("page_range", "pages", "page"):
        value = metadata.get(key)
        if value not in (None, ""):
            return str(value)
    start = metadata.get("start_page")
    end = metadata.get("end_page")
    if start and end:
        return f"{start}-{end}"
    if start:
        return str(start)
    return ""


def excerpt_text(text: str, limit: int) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r"[A-Za-z]:[\\/][^\s]+", "[local path removed]", cleaned)
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[: max(limit - 22, 0)].rstrip()} [excerpt truncated]"
