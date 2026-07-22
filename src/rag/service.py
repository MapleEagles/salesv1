from __future__ import annotations

from typing import Callable, Protocol

from src.generation.answer_generator import AnswerGenerator
from src.generation.models import AnswerGenerationRequest, GroundedAnswer, PromptBuildRequest, PromptBuildResult
from src.generation.prompt_builder import build_grounded_prompt
from src.rag.evidence_adapter import evidence_from_retrieval
from src.rag.models import RAGDiagnostics, RAGRequest, RAGResult
from src.retrieval.models import RetrievalQuery, RetrievalResult


class RetrieverProtocol(Protocol):
    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        ...


class AnswerGeneratorProtocol(Protocol):
    def generate(self, request: AnswerGenerationRequest) -> GroundedAnswer:
        ...


class RAGServiceError(RuntimeError):
    """Base error for RAG orchestration failures."""


class RetrievalStageError(RAGServiceError):
    """Raised when the retrieval stage fails."""


class PromptBuildStageError(RAGServiceError):
    """Raised when prompt construction fails."""


class AnswerGenerationStageError(RAGServiceError):
    """Raised when answer generation fails."""


PromptBuilder = Callable[[PromptBuildRequest], PromptBuildResult]


class RAGService:
    def __init__(
        self,
        retriever: RetrieverProtocol,
        prompt_builder: PromptBuilder = build_grounded_prompt,
        answer_generator: AnswerGeneratorProtocol | None = None,
    ) -> None:
        self.retriever = retriever
        self.prompt_builder = prompt_builder
        self.answer_generator = answer_generator or AnswerGenerator()

    def run(self, request: RAGRequest) -> RAGResult:
        retrieval_query = RetrievalQuery(
            text=request.query.strip(),
            top_k=request.top_k,
            fetch_k=request.fetch_k,
            minimum_similarity=request.minimum_similarity,
            title_weight=request.title_weight,
        )
        try:
            retrieval_result = self.retriever.retrieve(retrieval_query)
        except Exception as exc:
            raise RetrievalStageError("Retrieval stage failed.") from exc

        evidence = evidence_from_retrieval(retrieval_result)
        prompt_request = PromptBuildRequest(
            query=request.query.strip(),
            evidence=evidence,
            max_evidence_items=request.max_evidence_items,
            max_context_characters=request.max_context_characters,
            language=request.language,
        )
        try:
            prompt = self.prompt_builder(prompt_request)
        except Exception as exc:
            raise PromptBuildStageError("Prompt build stage failed.") from exc

        if not prompt.included_evidence:
            answer = local_no_evidence_answer(request.query)
        else:
            answer_request = AnswerGenerationRequest(
                prompt=prompt,
                model=request.model,
                temperature=request.temperature,
                max_output_tokens=request.max_output_tokens,
                validate_citations=request.validate_citations,
            )
            try:
                answer = self.answer_generator.generate(answer_request)
            except Exception as exc:
                raise AnswerGenerationStageError("Answer generation stage failed.") from exc

        return RAGResult(
            query=request.query.strip(),
            answer=answer,
            prompt=prompt,
            retrieval_results=[retrieval_result],
            diagnostics=diagnostics_from_result(retrieval_result, prompt, answer),
        )


def diagnostics_from_result(
    retrieval_result: RetrievalResult,
    prompt: PromptBuildResult,
    answer: GroundedAnswer,
) -> RAGDiagnostics:
    return RAGDiagnostics(
        retrieval_result_count=len(retrieval_result.chunks),
        included_evidence_count=len(prompt.included_evidence),
        excluded_evidence_count=len(prompt.excluded_evidence),
        context_character_count=prompt.context_character_count,
        cited_evidence_count=len(answer.cited_evidence_ids),
        unsupported_citation_count=len(answer.unsupported_citation_ids),
        insufficient_evidence=answer.insufficient_evidence,
    )


def local_no_evidence_answer(query: str) -> GroundedAnswer:
    answer_text = (
        "现有知识库证据不足，无法回答该问题。"
        if _looks_chinese(query)
        else "The current knowledge-base evidence is insufficient to answer this question."
    )
    return GroundedAnswer(
        answer_text=answer_text,
        cited_evidence_ids=[],
        available_evidence_ids=[],
        unsupported_citation_ids=[],
        insufficient_evidence=True,
        model="local-no-evidence",
        finish_reason=None,
        usage=None,
        raw_response_id=None,
    )


def _looks_chinese(text: str) -> bool:
    return any("\u4e00" <= character <= "\u9fff" for character in text)
