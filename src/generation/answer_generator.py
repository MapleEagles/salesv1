from __future__ import annotations

import re
from typing import Any

from src.embedding.config import MISSING_OPENAI_API_KEY_MESSAGE, resolve_openai_api_key
from src.generation.models import (
    AnswerGenerationRequest,
    GenerationUsage,
    GroundedAnswer,
)


CITATION_PATTERN = re.compile(r"\[E(\d+)\]")
INSUFFICIENT_EVIDENCE_PHRASES = (
    "现有证据不足",
    "无法根据提供的证据确定",
    "提供的信息不足",
    "证据中没有说明",
    "insufficient evidence",
    "cannot determine from the provided evidence",
    "the provided evidence does not establish",
    "not enough information",
)


class AnswerGenerationError(RuntimeError):
    """Base error for grounded answer generation failures."""


class EmptyModelResponseError(AnswerGenerationError):
    """Raised when the model returns no answer text."""


class UnsupportedCitationError(AnswerGenerationError):
    """Raised when answer text cites evidence outside the supplied prompt."""


class AnswerGenerator:
    def __init__(self, client: Any | None = None) -> None:
        self.client = client

    def generate(self, request: AnswerGenerationRequest) -> GroundedAnswer:
        model = resolve_generation_model(request.model)
        client = self.client or self._make_client()
        try:
            response = client.responses.create(
                model=model,
                instructions=request.prompt.system_prompt,
                input=request.prompt.user_prompt,
                temperature=request.temperature,
                max_output_tokens=request.max_output_tokens,
            )
        except self._openai_errors() as exc:
            raise AnswerGenerationError(sanitize_openai_error(exc)) from None

        answer_text = extract_answer_text(response)
        if not answer_text:
            raise EmptyModelResponseError("OpenAI answer generation returned no text.")

        available_ids = [evidence.evidence_id for evidence in request.prompt.included_evidence]
        cited_ids = extract_citation_ids(answer_text)
        unsupported_ids = [citation for citation in cited_ids if citation not in set(available_ids)]

        return GroundedAnswer(
            answer_text=answer_text,
            cited_evidence_ids=cited_ids,
            available_evidence_ids=available_ids,
            unsupported_citation_ids=unsupported_ids,
            insufficient_evidence=detect_insufficient_evidence(answer_text),
            model=model,
            finish_reason=extract_finish_reason(response),
            usage=extract_usage(response),
            raw_response_id=_optional_str(response, "id"),
        )

    def _make_client(self) -> Any:
        resolution = resolve_openai_api_key()
        api_key = resolution.secret_value()
        if not api_key:
            raise AnswerGenerationError(MISSING_OPENAI_API_KEY_MESSAGE)
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise AnswerGenerationError("openai is required for answer generation.") from exc
        return OpenAI(api_key=api_key, timeout=30.0)

    def _openai_errors(self) -> tuple[type[BaseException], ...]:
        try:
            from openai import (
                APIConnectionError,
                APITimeoutError,
                AuthenticationError,
                BadRequestError,
                NotFoundError,
                RateLimitError,
            )
        except ImportError:
            return (TimeoutError, OSError)
        return (
            AuthenticationError,
            RateLimitError,
            BadRequestError,
            NotFoundError,
            APIConnectionError,
            APITimeoutError,
            TimeoutError,
            OSError,
        )


def default_generation_model() -> str:
    from src.config import get_settings

    return get_settings().openai_generation_model


def make_answer_generation_request(
    prompt: Any,
    model: str | None = None,
    temperature: float = 0.1,
    max_output_tokens: int = 1200,
    validate_citations: bool = True,
) -> AnswerGenerationRequest:
    return AnswerGenerationRequest(
        prompt=prompt,
        model=resolve_generation_model(model),
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        validate_citations=validate_citations,
    )


def resolve_generation_model(model: str | None) -> str:
    selected = default_generation_model() if model is None else model
    cleaned = selected.strip()
    if not cleaned:
        raise AnswerGenerationError("OPENAI_GENERATION_MODEL must not be blank.")
    return cleaned


def sanitize_openai_error(exc: BaseException) -> str:
    error_name = type(exc).__name__
    if error_name == "AuthenticationError":
        return "OpenAI authentication failed. Check OPENAI_API_KEY."
    if error_name == "RateLimitError":
        return "OpenAI rate limit reached. Try again later."
    if error_name == "BadRequestError":
        return "OpenAI rejected the generation request configuration."
    if error_name == "NotFoundError":
        return "Configured OpenAI generation model was not found."
    if error_name == "APIConnectionError":
        return "Could not connect to OpenAI."
    if error_name == "APITimeoutError" or isinstance(exc, TimeoutError):
        return "OpenAI generation request timed out."
    return "OpenAI answer generation request failed."


def extract_answer_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    pieces: list[str] = []
    for output_item in getattr(response, "output", ()) or ():
        for content_item in getattr(output_item, "content", ()) or ():
            text = getattr(content_item, "text", None)
            if isinstance(text, str) and text.strip():
                pieces.append(text.strip())
    return "\n".join(pieces).strip()


def extract_citation_ids(answer_text: str) -> list[str]:
    seen: set[str] = set()
    citations: list[str] = []
    for match in CITATION_PATTERN.finditer(answer_text):
        citation = f"E{match.group(1)}"
        if citation not in seen:
            seen.add(citation)
            citations.append(citation)
    return citations


def detect_insufficient_evidence(answer_text: str) -> bool:
    normalized = answer_text.casefold()
    return any(phrase.casefold() in normalized for phrase in INSUFFICIENT_EVIDENCE_PHRASES)


def extract_usage(response: Any) -> GenerationUsage | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    return GenerationUsage(
        input_tokens=_optional_int(usage, "input_tokens"),
        output_tokens=_optional_int(usage, "output_tokens"),
        total_tokens=_optional_int(usage, "total_tokens"),
    )


def extract_finish_reason(response: Any) -> str | None:
    finish_reason = _optional_str(response, "finish_reason")
    if finish_reason:
        return finish_reason
    for output_item in getattr(response, "output", ()) or ():
        finish_reason = _optional_str(output_item, "finish_reason")
        if finish_reason:
            return finish_reason
    return None


def _optional_str(obj: Any, name: str) -> str | None:
    value = getattr(obj, name, None)
    if value is None:
        return None
    return str(value)


def _optional_int(obj: Any, name: str) -> int | None:
    value = getattr(obj, name, None)
    if value is None:
        return None
    return int(value)
