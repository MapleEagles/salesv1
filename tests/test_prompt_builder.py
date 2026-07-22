from __future__ import annotations

import inspect

from src.generation.models import (
    TRUNCATION_MARKER,
    GroundedEvidence,
    PromptBuildRequest,
)
from src.generation import prompt_builder
from src.generation.prompt_builder import (
    build_grounded_prompt,
    build_prompt_from_retrieval_result,
)
from src.retrieval.models import (
    RetrievalDiagnostics,
    RetrievalQuery,
    RetrievalResult,
    RetrievalStatus,
    RetrievedChunk,
)


def make_evidence(
    index: int,
    *,
    section_id: str | None = None,
    content: str | None = None,
) -> GroundedEvidence:
    return GroundedEvidence(
        evidence_id="original",
        section_title=f"Section {index}",
        content=content if content is not None else f"Evidence text {index}",
        source_name=f"document-{index}.pdf",
        document_id=f"doc-{index}",
        section_id=section_id or f"section-{index}",
        chunk_id=f"chunk-{index}",
        final_score=1.0 - (index * 0.01),
    )


def build_request(*evidence: GroundedEvidence, **overrides: object) -> PromptBuildRequest:
    values = {
        "query": "How should this adhesive issue be diagnosed?",
        "evidence": tuple(evidence),
    }
    values.update(overrides)
    return PromptBuildRequest(**values)


def test_evidence_order_is_preserved() -> None:
    first = make_evidence(1)
    second = make_evidence(2)

    result = build_grounded_prompt(build_request(first, second))

    assert [item.chunk_id for item in result.included_evidence] == ["chunk-1", "chunk-2"]


def test_stable_evidence_labels_are_assigned() -> None:
    result = build_grounded_prompt(build_request(make_evidence(1), make_evidence(2)))

    assert [item.evidence_id for item in result.included_evidence] == ["E1", "E2"]
    assert result.user_prompt.index("[E1]") < result.user_prompt.index("[E2]")


def test_duplicate_sections_are_removed() -> None:
    result = build_grounded_prompt(
        build_request(make_evidence(1, section_id="same"), make_evidence(2, section_id="same"))
    )

    assert [item.chunk_id for item in result.included_evidence] == ["chunk-1"]
    assert result.excluded_evidence[0].reason == "duplicate_section"


def test_duplicate_normalized_evidence_text_is_removed() -> None:
    result = build_grounded_prompt(
        build_request(
            make_evidence(1, content="Same    Evidence\nText"),
            make_evidence(2, content="same evidence text"),
        )
    )

    assert [item.chunk_id for item in result.included_evidence] == ["chunk-1"]
    assert result.excluded_evidence[0].reason == "duplicate_text"


def test_empty_evidence_is_ignored() -> None:
    result = build_grounded_prompt(build_request(make_evidence(1, content="   \n\t  ")))

    assert result.included_evidence == ()
    assert result.excluded_evidence[0].reason == "empty_content"
    assert "(No usable evidence was supplied.)" in result.user_prompt


def test_context_limit_is_enforced_and_truncation_marker_is_added() -> None:
    result = build_grounded_prompt(
        build_request(
            make_evidence(1, content="A" * 500),
            max_context_characters=140,
        )
    )

    assert result.context_character_count <= 140
    assert TRUNCATION_MARKER in result.included_evidence[0].content
    assert TRUNCATION_MARKER in result.user_prompt


def test_user_language_instruction_is_present() -> None:
    result = build_grounded_prompt(build_request(make_evidence(1), language="Chinese"))

    assert "Answer in Chinese." in result.user_prompt


def test_insufficient_evidence_instruction_is_present() -> None:
    result = build_grounded_prompt(build_request(make_evidence(1)))

    assert "insufficient" in result.system_prompt
    assert "If evidence is insufficient" in result.user_prompt


def test_prompt_builder_does_not_import_openai() -> None:
    source = inspect.getsource(prompt_builder)

    assert "openai" not in source.lower()


def test_original_retrieval_result_is_not_mutated() -> None:
    original_text = "B" * 500
    chunk = RetrievedChunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        document_title="Source document",
        section_id="section-1",
        section_title="Important section",
        chunk_type="body",
        text=original_text,
        rank=1,
        raw_distance=0.5,
        similarity_score=0.5,
        metadata={"file_name": "source.pdf"},
        vector_score=0.5,
        title_score=0.2,
        final_score=0.44,
    )
    retrieval_result = RetrievalResult(
        query=RetrievalQuery(text="question"),
        chunks=(chunk,),
        diagnostics=RetrievalDiagnostics(status=RetrievalStatus.SUCCESS, message="ok"),
    )

    result = build_prompt_from_retrieval_result(
        "question",
        retrieval_result,
        max_context_characters=150,
    )

    assert retrieval_result.chunks[0].text == original_text
    assert result.included_evidence[0].content != original_text
    assert TRUNCATION_MARKER in result.included_evidence[0].content
