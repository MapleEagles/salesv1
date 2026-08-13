from __future__ import annotations

import inspect
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.generation.answer_generator import (
    AnswerGenerationError,
    AnswerGenerator,
    EmptyModelResponseError,
    detect_insufficient_evidence,
    sanitize_openai_error,
)
from src.generation.models import (
    AnswerGenerationRequest,
    GroundedEvidence,
    PromptBuildResult,
)


class FakeResponses:
    def __init__(self, response: object | None = None, error: BaseException | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, response: object | None = None, error: BaseException | None = None) -> None:
        self.responses = FakeResponses(response=response, error=error)


def make_prompt() -> PromptBuildResult:
    evidence = (
        GroundedEvidence(
            evidence_id="E1",
            section_title="Bond failure",
            content="Surface oil can reduce adhesion.",
            source_name="adhesive.pdf",
            document_id="doc-1",
            section_id="section-1",
            chunk_id="chunk-1",
            final_score=0.92,
        ),
        GroundedEvidence(
            evidence_id="E2",
            section_title="Cure condition",
            content="Low temperature can slow curing.",
            source_name="process.pdf",
            document_id="doc-2",
            section_id="section-2",
            chunk_id="chunk-2",
            final_score=0.88,
        ),
    )
    return PromptBuildResult(
        system_prompt="system prompt",
        user_prompt="user prompt",
        included_evidence=evidence,
        excluded_evidence=(),
        context_character_count=80,
    )


def make_response(
    text: str | None,
    *,
    usage: object | None = None,
    finish_reason: str | None = "stop",
) -> object:
    output = (
        SimpleNamespace(finish_reason=finish_reason, content=(SimpleNamespace(text=text),))
        if text is not None
        else SimpleNamespace(finish_reason=finish_reason, content=())
    )
    return SimpleNamespace(id="resp-123", output_text=text, output=(output,), usage=usage)


@pytest.fixture(autouse=True)
def default_generation_model_fixture(monkeypatch) -> None:
    monkeypatch.setattr("src.generation.answer_generator.default_generation_model", lambda: "gpt-generation-test")


def test_one_api_call_per_generation_request() -> None:
    client = FakeClient(make_response("Answer [E1]"))
    generator = AnswerGenerator(client=client)

    generator.generate(AnswerGenerationRequest(prompt=make_prompt()))

    assert len(client.responses.calls) == 1


def test_system_and_user_prompts_are_passed_correctly() -> None:
    client = FakeClient(make_response("Answer [E1]"))
    prompt = make_prompt()

    AnswerGenerator(client=client).generate(AnswerGenerationRequest(prompt=prompt, model="gpt-test"))

    call = client.responses.calls[0]
    assert call["model"] == "gpt-test"
    assert call["instructions"] == prompt.system_prompt
    assert call["input"] == prompt.user_prompt
    assert call["temperature"] == 0.1
    assert call["max_output_tokens"] == 1200


def test_default_generation_model_is_passed_to_responses_create(monkeypatch) -> None:
    monkeypatch.setattr("src.generation.answer_generator.default_generation_model", lambda: "gpt-generation-default")
    client = FakeClient(make_response("Answer [E1]"))

    AnswerGenerator(client=client).generate(AnswerGenerationRequest(prompt=make_prompt(), model=None))

    assert client.responses.calls[0]["model"] == "gpt-generation-default"


def test_blank_model_is_rejected_before_api_call() -> None:
    client = FakeClient(make_response("Answer [E1]"))

    with pytest.raises(AnswerGenerationError, match="Configured generation model"):
        AnswerGenerator(client=client).generate(AnswerGenerationRequest(prompt=make_prompt(), model="   "))

    assert client.responses.calls == []


def test_answer_text_is_extracted() -> None:
    answer = AnswerGenerator(client=FakeClient(make_response("A grounded answer [E1]"))).generate(
        AnswerGenerationRequest(prompt=make_prompt())
    )

    assert answer.answer_text == "A grounded answer [E1]"


def test_cited_evidence_ids_are_extracted_in_first_appearance_order() -> None:
    answer = AnswerGenerator(client=FakeClient(make_response("First [E2], then [E1]."))).generate(
        AnswerGenerationRequest(prompt=make_prompt())
    )

    assert answer.cited_evidence_ids == ["E2", "E1"]


def test_duplicate_citations_are_removed() -> None:
    answer = AnswerGenerator(client=FakeClient(make_response("Use [E1] and [E1], then [E2]."))).generate(
        AnswerGenerationRequest(prompt=make_prompt())
    )

    assert answer.cited_evidence_ids == ["E1", "E2"]


def test_unsupported_citations_are_detected() -> None:
    answer = AnswerGenerator(client=FakeClient(make_response("Unsupported citation [E9]."))).generate(
        AnswerGenerationRequest(prompt=make_prompt())
    )

    assert answer.unsupported_citation_ids == ["E9"]


def test_available_evidence_ids_are_correct() -> None:
    answer = AnswerGenerator(client=FakeClient(make_response("Answer [E1]"))).generate(
        AnswerGenerationRequest(prompt=make_prompt())
    )

    assert answer.available_evidence_ids == ["E1", "E2"]


def test_chinese_insufficient_evidence_phrase_detection() -> None:
    assert detect_insufficient_evidence("现有证据不足，无法判断该失效原因。")


def test_english_insufficient_evidence_phrase_detection() -> None:
    assert detect_insufficient_evidence("There is insufficient evidence to establish this.")


def test_uncertainty_wording_alone_does_not_trigger_insufficient_evidence() -> None:
    assert not detect_insufficient_evidence("This may be related to surface contamination [E1].")


def test_empty_output_raises_focused_error() -> None:
    with pytest.raises(EmptyModelResponseError):
        AnswerGenerator(client=FakeClient(make_response("  "))).generate(
            AnswerGenerationRequest(prompt=make_prompt())
        )


def test_missing_usage_is_handled() -> None:
    answer = AnswerGenerator(client=FakeClient(make_response("Answer [E1]", usage=None))).generate(
        AnswerGenerationRequest(prompt=make_prompt())
    )

    assert answer.usage is None


def test_missing_finish_reason_is_handled() -> None:
    response = SimpleNamespace(id="resp-123", output_text="Answer [E1]", output=(), usage=None)

    answer = AnswerGenerator(client=FakeClient(response)).generate(AnswerGenerationRequest(prompt=make_prompt()))

    assert answer.finish_reason is None


def test_usage_is_extracted_when_present() -> None:
    usage = SimpleNamespace(input_tokens=10, output_tokens=20, total_tokens=30)

    answer = AnswerGenerator(client=FakeClient(make_response("Answer [E1]", usage=usage))).generate(
        AnswerGenerationRequest(prompt=make_prompt())
    )

    assert answer.usage is not None
    assert answer.usage.input_tokens == 10
    assert answer.usage.output_tokens == 20
    assert answer.usage.total_tokens == 30


def test_original_prompt_build_result_is_not_mutated() -> None:
    prompt = make_prompt()
    original = replace(prompt)

    AnswerGenerator(client=FakeClient(make_response("Answer [E1]"))).generate(AnswerGenerationRequest(prompt=prompt))

    assert prompt == original


def test_no_retrieval_function_is_called() -> None:
    source = inspect.getsource(AnswerGenerator)

    assert ".retrieve(" not in source


def test_api_errors_are_wrapped_without_exposing_secrets() -> None:
    secret = "sk-test-secret-value"
    client = FakeClient(error=TimeoutError(f"network failure using {secret}"))

    with pytest.raises(AnswerGenerationError) as exc_info:
        AnswerGenerator(client=client).generate(AnswerGenerationRequest(prompt=make_prompt()))

    assert "OpenAI generation request timed out." == str(exc_info.value)
    assert secret not in str(exc_info.value)


def test_sanitized_openai_error_mapping() -> None:
    AuthenticationError = type("AuthenticationError", (RuntimeError,), {})
    RateLimitError = type("RateLimitError", (RuntimeError,), {})
    BadRequestError = type("BadRequestError", (RuntimeError,), {})
    NotFoundError = type("NotFoundError", (RuntimeError,), {})
    APIConnectionError = type("APIConnectionError", (RuntimeError,), {})
    APITimeoutError = type("APITimeoutError", (RuntimeError,), {})

    assert sanitize_openai_error(AuthenticationError("secret prompt")) == "OpenAI authentication failed. Check OPENAI_API_KEY."
    assert sanitize_openai_error(RateLimitError("secret prompt")) == "OpenAI rate limit reached. Try again later."
    assert sanitize_openai_error(BadRequestError("secret prompt")) == "OpenAI rejected the generation request configuration."
    assert sanitize_openai_error(NotFoundError("secret prompt")) == "Configured OpenAI generation model was not found."
    assert sanitize_openai_error(APIConnectionError("secret prompt")) == "Could not connect to OpenAI."
    assert sanitize_openai_error(APITimeoutError("secret prompt")) == "OpenAI generation request timed out."
