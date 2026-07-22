from __future__ import annotations

import re
from dataclasses import replace

from src.generation.models import (
    DEFAULT_MAX_CONTEXT_CHARACTERS,
    DEFAULT_MAX_EVIDENCE_ITEMS,
    ExcludedEvidence,
    GroundedEvidence,
    PromptBuildRequest,
    PromptBuildResult,
    TRUNCATION_MARKER,
)
from src.retrieval.models import RetrievalResult, RetrievedChunk


SYSTEM_PROMPT = """You are a grounded technical assistant.

Answer only from the supplied evidence.
Do not invent facts, parameters, standards, experiments, or cases.
If the supplied evidence is insufficient, explicitly say what cannot be established.
Cite every substantive claim with evidence labels such as [E1].
Preserve distinctions, caveats, and uncertainty found in the evidence.
Do not mention vector scores, title scores, final scores, embeddings, retrieval, or other internal mechanics.
Answer in the same language as the user unless the prompt explicitly requests another language."""


def build_grounded_prompt(request: PromptBuildRequest) -> PromptBuildResult:
    if request.max_evidence_items < 1:
        raise ValueError("max_evidence_items must be at least 1.")
    if request.max_context_characters < 1:
        raise ValueError("max_context_characters must be at least 1.")

    selected, excluded = select_evidence(request)
    context_blocks: list[str] = []
    included: list[GroundedEvidence] = []
    context_count = 0

    for evidence in selected:
        label = f"E{len(included) + 1}"
        labeled = replace(evidence, evidence_id=label)
        block_prefix = _evidence_block_prefix(labeled)
        block_suffix = "\n"
        full_content = labeled.content.strip()
        full_block = f"{block_prefix}{full_content}{block_suffix}"
        remaining = request.max_context_characters - context_count
        if remaining <= len(block_prefix) + len(block_suffix):
            excluded.append(ExcludedEvidence(evidence=evidence, reason="context_limit"))
            continue
        if len(full_block) > remaining:
            allowed_content_length = remaining - len(block_prefix) - len(block_suffix)
            content = _truncate_content(full_content, allowed_content_length)
            if not content:
                excluded.append(ExcludedEvidence(evidence=evidence, reason="context_limit"))
                continue
            full_block = f"{block_prefix}{content}{block_suffix}"
            labeled = replace(labeled, content=content)

        context_blocks.append(full_block)
        included.append(labeled)
        context_count += len(full_block)

    user_prompt = _user_prompt(request.query, context_blocks, request.language)
    return PromptBuildResult(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        included_evidence=tuple(included),
        excluded_evidence=tuple(excluded),
        context_character_count=context_count,
    )


def build_prompt_from_retrieval_result(
    query: str,
    retrieval_result: RetrievalResult,
    max_evidence_items: int = DEFAULT_MAX_EVIDENCE_ITEMS,
    max_context_characters: int = DEFAULT_MAX_CONTEXT_CHARACTERS,
    language: str | None = None,
) -> PromptBuildResult:
    request = PromptBuildRequest(
        query=query,
        evidence=evidence_from_retrieval_result(retrieval_result),
        max_evidence_items=max_evidence_items,
        max_context_characters=max_context_characters,
        language=language,
    )
    return build_grounded_prompt(request)


def evidence_from_retrieval_result(retrieval_result: RetrievalResult) -> tuple[GroundedEvidence, ...]:
    return tuple(evidence_from_chunk(chunk) for chunk in sorted(retrieval_result.chunks, key=lambda item: item.rank))


def evidence_from_chunk(chunk: RetrievedChunk) -> GroundedEvidence:
    source_name = str(chunk.metadata.get("source_name") or chunk.metadata.get("file_name") or chunk.document_title or "")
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


def select_evidence(request: PromptBuildRequest) -> tuple[list[GroundedEvidence], list[ExcludedEvidence]]:
    included: list[GroundedEvidence] = []
    excluded: list[ExcludedEvidence] = []
    seen_sections: set[str] = set()
    seen_text: set[str] = set()

    for evidence in request.evidence:
        content = evidence.content.strip()
        if not content:
            excluded.append(ExcludedEvidence(evidence=evidence, reason="empty_content"))
            continue
        section_key = evidence.section_id.strip()
        if section_key and section_key in seen_sections:
            excluded.append(ExcludedEvidence(evidence=evidence, reason="duplicate_section"))
            continue
        normalized_text = normalize_evidence_text(content)
        if normalized_text in seen_text:
            excluded.append(ExcludedEvidence(evidence=evidence, reason="duplicate_text"))
            continue
        if len(included) >= request.max_evidence_items:
            excluded.append(ExcludedEvidence(evidence=evidence, reason="item_limit"))
            continue

        included.append(evidence)
        if section_key:
            seen_sections.add(section_key)
        seen_text.add(normalized_text)

    return included, excluded


def normalize_evidence_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _evidence_block_prefix(evidence: GroundedEvidence) -> str:
    return (
        f"[{evidence.evidence_id}]\n"
        f"Section: {evidence.section_title.strip() or 'Untitled section'}\n"
        f"Source: {evidence.source_name.strip() or 'Unknown source'}\n"
        "Content:\n"
    )


def _truncate_content(content: str, max_length: int) -> str:
    marker = TRUNCATION_MARKER
    if max_length <= len(marker):
        return ""
    available = max_length - len(marker) - 1
    if available <= 0:
        return ""
    return f"{content[:available].rstrip()}\n{marker}"


def _user_prompt(query: str, evidence_blocks: list[str], language: str | None) -> str:
    language_line = f"- Answer in {language}.\n" if language else "- Answer in the same language as the user question.\n"
    evidence_text = "\n".join(evidence_blocks).strip()
    if not evidence_text:
        evidence_text = "(No usable evidence was supplied.)"
    return (
        f"User question:\n{query.strip()}\n\n"
        "Evidence:\n\n"
        f"{evidence_text}\n\n"
        "Answer requirements:\n"
        "- Answer the question directly.\n"
        "- Use only the evidence above.\n"
        "- Cite every substantive claim.\n"
        "- If evidence is insufficient, say what cannot be established.\n"
        f"{language_line}"
    )
