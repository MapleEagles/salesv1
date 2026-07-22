from __future__ import annotations

from src.generation.models import GroundedEvidence
from src.retrieval.models import RetrievalResult, RetrievedChunk


def evidence_from_retrieval(retrieval_result: RetrievalResult) -> tuple[GroundedEvidence, ...]:
    return tuple(evidence_from_chunk(chunk) for chunk in sorted(retrieval_result.chunks, key=lambda item: item.rank))


def evidence_from_chunk(chunk: RetrievedChunk) -> GroundedEvidence:
    metadata = dict(chunk.metadata)
    source_name = str(
        metadata.get("source_name")
        or metadata.get("file_name")
        or metadata.get("source")
        or chunk.document_title
        or ""
    )
    return GroundedEvidence(
        evidence_id="",
        section_title=chunk.section_title,
        content=chunk.text,
        source_name=source_name,
        document_id=chunk.document_id,
        section_id=chunk.section_id,
        chunk_id=chunk.chunk_id,
        final_score=chunk.final_score if chunk.final_score is not None else chunk.similarity_score,
    )
