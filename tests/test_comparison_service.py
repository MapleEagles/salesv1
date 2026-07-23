from __future__ import annotations

import pytest

from src.comparison.models import ComparisonContext, ComparisonEvidenceStatus, ComparisonRequest
from src.comparison.service import ComparisonService, ComparisonValidationError, validate_request
from src.generation.models import GenerationUsage, GroundedAnswer, GroundedEvidence, PromptBuildResult
from src.rag.models import RAGDiagnostics, RAGResult


def test_two_products_accepted_and_order_preserved() -> None:
    request = validate_request(ComparisonRequest((" A ", "B"), ("viscosity",)))

    assert request.products == ("A", "B")


def test_one_product_more_than_four_duplicate_and_blank_criteria_rejected() -> None:
    with pytest.raises(ComparisonValidationError):
        validate_request(ComparisonRequest(("A",), ("viscosity",)))
    with pytest.raises(ComparisonValidationError):
        validate_request(ComparisonRequest(("A", "B", "C", "D", "E"), ("viscosity",)))
    with pytest.raises(ComparisonValidationError):
        validate_request(ComparisonRequest(("A", "a"), ("viscosity",)))
    with pytest.raises(ComparisonValidationError):
        validate_request(ComparisonRequest(("A", "B"), ()))


def test_unicode_product_names_accepted() -> None:
    request = validate_request(ComparisonRequest(("胶水A", "胶水B"), ("substrate_compatibility",)))

    assert request.products == ("胶水A", "胶水B")


def test_service_uses_rag_service_and_product_comparison_template() -> None:
    rag = FakeRAGService(make_rag_result())
    service = ComparisonService(rag)

    result = service.run(ComparisonRequest(("A123", "B456"), ("viscosity", "service_temperature"), ComparisonContext(application_context="PET/AL")), model="gpt-test")

    assert rag.calls == 1
    assert "Answer template: Product Comparison" in rag.last_query
    assert "A123, B456" in rag.last_query
    assert result.raw_answer
    assert result.answer_display.cited_evidence_ids == ("E1",)
    assert result.structured is True


def test_no_winner_when_evidence_insufficient() -> None:
    rag = FakeRAGService(make_rag_result(insufficient=True))
    result = ComparisonService(rag).run(ComparisonRequest(("A", "B"), ("viscosity",)))

    assert result.recommendation.best_fit_product is None
    assert result.recommendation.evidence_status == ComparisonEvidenceStatus.NOT_FOUND


def test_service_does_not_expose_retriever_or_openai_api() -> None:
    assert not hasattr(ComparisonService, "retrieve")
    assert not hasattr(ComparisonService, "OpenAI")


class FakeRAGService:
    def __init__(self, result: RAGResult) -> None:
        self.result = result
        self.calls = 0
        self.last_query = ""

    def run(self, request) -> RAGResult:
        self.calls += 1
        self.last_query = request.query
        return self.result


def make_rag_result(insufficient: bool = False) -> RAGResult:
    answer_text = """
| Criterion | A123 | B456 |
| --- | --- | --- |
| Viscosity | 1200 mPa.s [Supported] [E1] | Not stated [Not found] |
| Service Temperature | Conflicting values [Conflicting] [E1] [E2] | 85℃ [Supported] [E1] |

Recommendation
No grounded winner can be selected from the available evidence.
"""
    if insufficient:
        answer_text = "The available evidence is insufficient to recommend a winner."
    evidence = (GroundedEvidence("E1", "Data", "content", "file.pdf", "doc", "sec", "chunk", 0.8),)
    return RAGResult(
        query="query",
        answer=GroundedAnswer(
            answer_text=answer_text,
            cited_evidence_ids=["E1"],
            available_evidence_ids=["E1"],
            unsupported_citation_ids=[],
            insufficient_evidence=insufficient,
            model="gpt-test",
            finish_reason="stop",
            usage=GenerationUsage(total_tokens=10),
        ),
        prompt=PromptBuildResult("system", "user", evidence, (), 10),
        retrieval_results=[],
        diagnostics=RAGDiagnostics(1, 1, 0, 10, 1, 0, insufficient),
    )
