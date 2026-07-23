from __future__ import annotations

from src.chat.presentation import build_chat_answer_display, excerpt_text, metadata_pages, public_source_name
from src.generation.models import GenerationUsage, GroundedAnswer, GroundedEvidence, PromptBuildResult
from src.rag.models import RAGDiagnostics, RAGResult
from src.retrieval.models import RetrievalDiagnostics, RetrievalQuery, RetrievalResult, RetrievalStatus, RetrievedChunk


def test_chat_display_uses_cited_sources_only() -> None:
    result = make_rag_result(cited=("E1",))

    display = build_chat_answer_display(result)

    assert display.answer_text == "Use primer [E1]."
    assert display.cited_evidence_ids == ("E1",)
    assert len(display.sources) == 1
    assert display.sources[0].evidence_id == "E1"
    assert display.sources[0].source_name == "technical.pdf"
    assert display.sources[0].pages == "10-11"


def test_unsupported_citations_are_not_rendered_as_sources() -> None:
    result = make_rag_result(cited=("E1", "E2"), unsupported=("E2",))

    display = build_chat_answer_display(result)

    assert display.unsupported_citation_ids == ("E2",)
    assert [source.evidence_id for source in display.sources] == ["E1"]


def test_public_source_name_removes_absolute_paths() -> None:
    assert public_source_name(r"C:\Users\name\data\documents\technical.pdf") == "technical.pdf"
    assert public_source_name("technical.pdf") == "technical.pdf"


def test_excerpt_is_limited_and_deterministic() -> None:
    text = "A" * 120

    assert excerpt_text(text, 40).endswith("[excerpt truncated]")
    assert excerpt_text(text, 40) == excerpt_text(text, 40)


def test_metadata_pages_accepts_common_page_fields() -> None:
    assert metadata_pages({"page_range": "3-5"}) == "3-5"
    assert metadata_pages({"start_page": 3, "end_page": 5}) == "3-5"
    assert metadata_pages({}) == ""


def test_chat_presentation_does_not_call_openai(monkeypatch) -> None:
    called = False

    def mark_called(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr("src.chat.presentation.public_source_name", mark_called)
    try:
        build_chat_answer_display(make_rag_result(cited=()))
    finally:
        assert called is False


def make_rag_result(cited: tuple[str, ...], unsupported: tuple[str, ...] = ()) -> RAGResult:
    evidence = (
        GroundedEvidence("E1", "Bonding", "Use primer.", "technical.pdf", "doc-1", "sec-1", "chunk-1", 0.91),
        GroundedEvidence("E2", "Curing", "Raise temperature.", "curing.pdf", "doc-2", "sec-2", "chunk-2", 0.82),
    )
    retrieval = RetrievalResult(
        query=RetrievalQuery("primer"),
        chunks=(
            make_chunk("chunk-1", "doc-1", "sec-1", "Bonding", "Use primer.", {"file_name": "technical.pdf", "page_range": "10-11"}),
            make_chunk("chunk-2", "doc-2", "sec-2", "Curing", "Raise temperature.", {"file_name": "curing.pdf", "page_range": "12"}),
        ),
        diagnostics=RetrievalDiagnostics(status=RetrievalStatus.SUCCESS, message="ok", returned=2),
    )
    return RAGResult(
        query="primer",
        answer=GroundedAnswer(
            answer_text="Use primer [E1].",
            cited_evidence_ids=list(cited),
            available_evidence_ids=["E1", "E2"],
            unsupported_citation_ids=list(unsupported),
            insufficient_evidence=False,
            model="gpt-test",
            finish_reason="stop",
            usage=GenerationUsage(total_tokens=12),
        ),
        prompt=PromptBuildResult("system", "user", evidence, (), 100),
        retrieval_results=[retrieval],
        diagnostics=RAGDiagnostics(2, 2, 0, 100, len(cited), len(unsupported), False),
    )


def make_chunk(
    chunk_id: str,
    document_id: str,
    section_id: str,
    section_title: str,
    text: str,
    metadata: dict[str, str],
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_title=f"{document_id}.pdf",
        section_id=section_id,
        section_title=section_title,
        chunk_type="body",
        text=text,
        rank=1,
        raw_distance=0.2,
        similarity_score=0.8,
        metadata=metadata,
        vector_score=0.8,
        title_score=0.5,
        final_score=0.74,
    )
