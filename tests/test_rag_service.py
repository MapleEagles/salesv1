from __future__ import annotations

from copy import deepcopy

import pytest

from src.generation.models import GroundedAnswer, GroundedEvidence, PromptBuildRequest, PromptBuildResult
from src.rag.evidence_adapter import evidence_from_retrieval
from src.rag.models import RAGRequest
from src.rag.service import (
    AnswerGenerationStageError,
    PromptBuildStageError,
    RAGService,
    RetrievalStageError,
)
from src.retrieval.models import (
    DEFAULT_TITLE_WEIGHT,
    RetrievalDiagnostics,
    RetrievalQuery,
    RetrievalResult,
    RetrievalStatus,
    RetrievedChunk,
)


class FakeRetriever:
    def __init__(self, result: RetrievalResult | None = None, error: BaseException | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[RetrievalQuery] = []

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        self.calls.append(query)
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result


class FakePromptBuilder:
    def __init__(self, result: PromptBuildResult | None = None, error: BaseException | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[PromptBuildRequest] = []

    def __call__(self, request: PromptBuildRequest) -> PromptBuildResult:
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        if self.result is not None:
            return self.result
        included = tuple(
            GroundedEvidence(
                evidence_id=f"E{index + 1}",
                section_title=evidence.section_title,
                content=evidence.content,
                source_name=evidence.source_name,
                document_id=evidence.document_id,
                section_id=evidence.section_id,
                chunk_id=evidence.chunk_id,
                final_score=evidence.final_score,
            )
            for index, evidence in enumerate(request.evidence[: request.max_evidence_items])
            if evidence.content.strip()
        )
        return PromptBuildResult(
            system_prompt="system",
            user_prompt="user",
            included_evidence=included,
            excluded_evidence=(),
            context_character_count=sum(len(evidence.content) for evidence in included),
        )


class FakeAnswerGenerator:
    def __init__(self, answer: GroundedAnswer | None = None, error: BaseException | None = None) -> None:
        self.answer = answer or GroundedAnswer(
            answer_text="Generated answer [E1]",
            cited_evidence_ids=["E1"],
            available_evidence_ids=["E1"],
            unsupported_citation_ids=[],
            insufficient_evidence=False,
            model="gpt-test",
            finish_reason="stop",
            usage=None,
            raw_response_id="resp-1",
        )
        self.error = error
        self.calls: list[object] = []

    def generate(self, request: object) -> GroundedAnswer:
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return self.answer


def make_chunk(
    index: int,
    *,
    rank: int | None = None,
    source_name: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chunk-{index}",
        document_id=f"doc-{index}",
        document_title=f"Document {index}",
        section_id=f"section-{index}",
        section_title=f"Section {index}",
        chunk_type="body",
        text=f"Evidence content {index}",
        rank=rank or index,
        raw_distance=0.1 * index,
        similarity_score=0.9 - (0.1 * index),
        metadata={"file_name": source_name or f"source-{index}.pdf"},
        vector_score=0.9 - (0.1 * index),
        title_score=0.2,
        final_score=0.7 - (0.01 * index),
    )


def make_retrieval_result(*chunks: RetrievedChunk) -> RetrievalResult:
    return RetrievalResult(
        query=RetrievalQuery(text="adhesive failure"),
        chunks=tuple(chunks),
        diagnostics=RetrievalDiagnostics(
            status=RetrievalStatus.SUCCESS if chunks else RetrievalStatus.NO_RESULTS,
            message="ok",
            returned=len(chunks),
        ),
    )


def make_service(
    retrieval_result: RetrievalResult,
    *,
    prompt_builder: FakePromptBuilder | None = None,
    answer_generator: FakeAnswerGenerator | None = None,
) -> tuple[RAGService, FakeRetriever, FakePromptBuilder, FakeAnswerGenerator]:
    retriever = FakeRetriever(retrieval_result)
    builder = prompt_builder or FakePromptBuilder()
    generator = answer_generator or FakeAnswerGenerator()
    return RAGService(retriever, builder, generator), retriever, builder, generator


def test_retriever_called_exactly_once() -> None:
    service, retriever, _, _ = make_service(make_retrieval_result(make_chunk(1)))

    service.run(RAGRequest(query="adhesive failure"))

    assert len(retriever.calls) == 1


def test_prompt_builder_called_exactly_once_when_evidence_exists() -> None:
    service, _, builder, _ = make_service(make_retrieval_result(make_chunk(1)))

    service.run(RAGRequest(query="adhesive failure"))

    assert len(builder.calls) == 1


def test_answer_generator_called_exactly_once_when_evidence_exists() -> None:
    service, _, _, generator = make_service(make_retrieval_result(make_chunk(1)))

    service.run(RAGRequest(query="adhesive failure"))

    assert len(generator.calls) == 1


def test_correct_execution_order() -> None:
    order: list[str] = []
    retriever = FakeRetriever(make_retrieval_result(make_chunk(1)))
    builder = FakePromptBuilder()
    generator = FakeAnswerGenerator()

    original_retrieve = retriever.retrieve
    original_build = builder.__call__
    original_generate = generator.generate

    def retrieve(query: RetrievalQuery) -> RetrievalResult:
        order.append("retrieve")
        return original_retrieve(query)

    def build(request: PromptBuildRequest) -> PromptBuildResult:
        order.append("prompt")
        return original_build(request)

    def generate(request: object) -> GroundedAnswer:
        order.append("answer")
        return original_generate(request)

    retriever.retrieve = retrieve  # type: ignore[method-assign]
    generator.generate = generate  # type: ignore[method-assign]

    RAGService(retriever, build, generator).run(RAGRequest(query="adhesive failure"))

    assert order == ["retrieve", "prompt", "answer"]


def test_request_fields_are_mapped_correctly() -> None:
    service, retriever, builder, generator = make_service(make_retrieval_result(make_chunk(1)))

    service.run(
        RAGRequest(
            query=" adhesive failure ",
            top_k=3,
            fetch_k=9,
            minimum_similarity=0.42,
            title_weight=0.2,
            max_evidence_items=2,
            max_context_characters=200,
            language="Chinese",
            model="gpt-test",
            temperature=0.2,
            max_output_tokens=321,
            validate_citations=False,
        )
    )

    retrieval_query = retriever.calls[0]
    assert retrieval_query.text == "adhesive failure"
    assert retrieval_query.top_k == 3
    assert retrieval_query.fetch_k == 9
    assert retrieval_query.minimum_similarity == 0.42
    assert retrieval_query.title_weight == 0.2
    assert builder.calls[0].max_evidence_items == 2
    assert builder.calls[0].max_context_characters == 200
    assert builder.calls[0].language == "Chinese"
    answer_request = generator.calls[0]
    assert answer_request.model == "gpt-test"
    assert answer_request.temperature == 0.2
    assert answer_request.max_output_tokens == 321
    assert answer_request.validate_citations is False


def test_retrieval_order_is_preserved_in_grounded_evidence() -> None:
    retrieval_result = make_retrieval_result(make_chunk(2, rank=2), make_chunk(1, rank=1))

    evidence = evidence_from_retrieval(retrieval_result)

    assert [item.chunk_id for item in evidence] == ["chunk-1", "chunk-2"]


def test_source_and_section_metadata_are_mapped_correctly() -> None:
    evidence = evidence_from_retrieval(make_retrieval_result(make_chunk(1, source_name="technical file.pdf")))

    assert evidence[0].source_name == "technical file.pdf"
    assert evidence[0].section_title == "Section 1"
    assert evidence[0].section_id == "section-1"


def test_final_score_is_preserved() -> None:
    chunk = make_chunk(1)

    evidence = evidence_from_retrieval(make_retrieval_result(chunk))

    assert evidence[0].final_score == chunk.final_score


def test_result_includes_retrieval_prompt_answer_and_diagnostics() -> None:
    service, _, _, _ = make_service(make_retrieval_result(make_chunk(1)))

    result = service.run(RAGRequest(query="adhesive failure"))

    assert result.retrieval_results
    assert result.prompt.included_evidence
    assert result.answer.answer_text == "Generated answer [E1]"
    assert result.diagnostics.retrieval_result_count == 1
    assert result.diagnostics.included_evidence_count == 1


def test_unsupported_citation_count_is_correct() -> None:
    answer = GroundedAnswer(
        answer_text="Answer [E1] [E9]",
        cited_evidence_ids=["E1", "E9"],
        available_evidence_ids=["E1"],
        unsupported_citation_ids=["E9"],
        insufficient_evidence=False,
        model="gpt-test",
    )
    service, _, _, _ = make_service(
        make_retrieval_result(make_chunk(1)),
        answer_generator=FakeAnswerGenerator(answer),
    )

    result = service.run(RAGRequest(query="adhesive failure"))

    assert result.diagnostics.unsupported_citation_count == 1


def test_insufficient_evidence_is_propagated() -> None:
    answer = GroundedAnswer(
        answer_text="Insufficient evidence.",
        cited_evidence_ids=[],
        available_evidence_ids=["E1"],
        unsupported_citation_ids=[],
        insufficient_evidence=True,
        model="gpt-test",
    )
    service, _, _, _ = make_service(
        make_retrieval_result(make_chunk(1)),
        answer_generator=FakeAnswerGenerator(answer),
    )

    result = service.run(RAGRequest(query="adhesive failure"))

    assert result.diagnostics.insufficient_evidence is True


def test_no_evidence_path_does_not_call_answer_generator() -> None:
    service, _, _, generator = make_service(make_retrieval_result())

    service.run(RAGRequest(query="adhesive failure"))

    assert generator.calls == []


def test_no_evidence_path_returns_local_insufficient_answer() -> None:
    service, _, _, _ = make_service(make_retrieval_result())

    result = service.run(RAGRequest(query="adhesive failure"))

    assert result.answer.model == "local-no-evidence"
    assert result.answer.insufficient_evidence is True
    assert result.answer.cited_evidence_ids == []
    assert "insufficient" in result.answer.answer_text


def test_no_evidence_path_returns_chinese_local_answer_for_chinese_query() -> None:
    service, _, _, _ = make_service(make_retrieval_result())

    result = service.run(RAGRequest(query="胶粘剂为什么失效？"))

    assert result.answer.model == "local-no-evidence"
    assert "证据不足" in result.answer.answer_text


def test_retrieval_failure_is_wrapped_as_retrieval_stage_error() -> None:
    service = RAGService(FakeRetriever(error=RuntimeError("database unavailable")), FakePromptBuilder(), FakeAnswerGenerator())

    with pytest.raises(RetrievalStageError) as exc_info:
        service.run(RAGRequest(query="adhesive failure"))

    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_prompt_failure_is_wrapped_as_prompt_stage_error() -> None:
    service, _, _, _ = make_service(
        make_retrieval_result(make_chunk(1)),
        prompt_builder=FakePromptBuilder(error=ValueError("bad prompt")),
    )

    with pytest.raises(PromptBuildStageError) as exc_info:
        service.run(RAGRequest(query="adhesive failure"))

    assert isinstance(exc_info.value.__cause__, ValueError)


def test_generation_failure_is_wrapped_as_answer_stage_error() -> None:
    service, _, _, _ = make_service(
        make_retrieval_result(make_chunk(1)),
        answer_generator=FakeAnswerGenerator(error=RuntimeError("api failed")),
    )

    with pytest.raises(AnswerGenerationStageError) as exc_info:
        service.run(RAGRequest(query="adhesive failure"))

    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_input_models_are_not_mutated() -> None:
    retrieval_result = make_retrieval_result(make_chunk(1))
    request = RAGRequest(query="adhesive failure")
    retrieval_before = deepcopy(retrieval_result)
    request_before = deepcopy(request)
    service, _, _, _ = make_service(retrieval_result)

    service.run(request)

    assert retrieval_result == retrieval_before
    assert request == request_before


def test_blank_query_is_rejected() -> None:
    with pytest.raises(ValueError, match="query"):
        RAGRequest(query="   ")


def test_fetch_k_below_top_k_is_rejected() -> None:
    with pytest.raises(ValueError, match="fetch_k"):
        RAGRequest(query="adhesive failure", top_k=5, fetch_k=4)


def test_default_title_weight_is_used() -> None:
    assert RAGRequest(query="adhesive failure").title_weight == DEFAULT_TITLE_WEIGHT
