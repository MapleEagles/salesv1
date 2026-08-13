from __future__ import annotations

from urllib.error import URLError

import pytest

from src.embedding.config import EmbeddingConfig, get_embedding_config
from src.embedding.embedding_service import EmbeddingService
from src.embedding.ollama_provider import OLLAMA_CONNECTION_ERROR, OllamaEmbeddingProvider
from src.generation.answer_generator import AnswerGenerationError, AnswerGenerator, EmptyModelResponseError
from src.generation.models import AnswerGenerationRequest
from tests.test_answer_generator import FakeClient, make_prompt, make_response


class FakeOllamaEmbeddingProvider(OllamaEmbeddingProvider):
    def __init__(self, response: dict[str, object] | None = None, error: BaseException | None = None) -> None:
        super().__init__(EmbeddingConfig(provider="ollama", model_name="bge-m3:latest", base_url="http://localhost"))
        self.response = response or {"embeddings": [[1.0, 2.0], [3.0, 4.0]]}
        self.error = error
        self.payloads: list[dict[str, object]] = []

    def _post_json(self, path: str, payload: dict[str, object]) -> dict[str, object]:
        self.payloads.append(payload)
        if self.error is not None:
            raise self.error
        return self.response


class FakeOllamaAnswerGenerator(AnswerGenerator):
    def __init__(self, response: dict[str, object]) -> None:
        super().__init__(provider="ollama", base_url="http://localhost")
        self.response = response
        self.payloads: list[dict[str, object]] = []

    def _post_ollama_chat(self, payload: dict[str, object]) -> dict[str, object]:
        self.payloads.append(payload)
        return self.response


def test_embedding_config_parses_ollama_provider(monkeypatch) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "OLLAMA")
    monkeypatch.setenv("OLLAMA_EMBEDDING_MODEL", "bge-m3:latest")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/")

    config = get_embedding_config()

    assert config.provider == "ollama"
    assert config.model_name == "bge-m3:latest"
    assert config.base_url == "http://127.0.0.1:11434"


def test_embedding_config_parses_openai_provider(monkeypatch) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    config = get_embedding_config()

    assert config.provider == "openai"
    assert config.model_name == "text-embedding-3-small"


def test_ollama_embedding_batch_response_and_dimension() -> None:
    provider = FakeOllamaEmbeddingProvider()

    vectors = provider.embed_batch(["one", "two"])

    assert vectors == [(1.0, 2.0), (3.0, 4.0)]
    assert provider.dimension() == 2
    assert provider.provider_name() == "ollama"
    assert provider.payloads[0]["input"] == ["one", "two"]


def test_ollama_embedding_network_error_is_sanitized() -> None:
    provider = FakeOllamaEmbeddingProvider(error=URLError("connection refused"))

    with pytest.raises(RuntimeError, match=OLLAMA_CONNECTION_ERROR):
        provider.embed_batch(["one"])


def test_embedding_service_selects_ollama_provider(tmp_path) -> None:
    service = EmbeddingService(
        tmp_path / "database" / "test.db",
        config=EmbeddingConfig(provider="ollama", model_name="bge-m3:latest", base_url="http://localhost"),
    )

    assert service.provider.provider_name() == "ollama"


def test_embedding_service_selects_openai_provider_without_constructing_client(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("src.embedding.openai_provider.OpenAIEmbeddingProvider._make_client", lambda self, api_key: object())
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    service = EmbeddingService(
        tmp_path / "database" / "test.db",
        config=EmbeddingConfig(provider="openai", model_name="text-embedding-3-small"),
    )

    assert service.provider.provider_name() == "openai"


def test_ollama_generation_success_and_citations() -> None:
    generator = FakeOllamaAnswerGenerator(
        {
            "model": "qwen3:14b",
            "message": {"content": "Grounded answer [E1]"},
            "done_reason": "stop",
            "prompt_eval_count": 7,
            "eval_count": 11,
        }
    )

    answer = generator.generate(AnswerGenerationRequest(prompt=make_prompt(), model="qwen3:14b"))

    assert answer.answer_text == "Grounded answer [E1]"
    assert answer.cited_evidence_ids == ["E1"]
    assert answer.unsupported_citation_ids == []
    assert answer.model == "qwen3:14b"
    assert answer.finish_reason == "stop"
    assert answer.usage is not None
    assert answer.usage.input_tokens == 7
    assert answer.usage.output_tokens == 11
    assert answer.usage.total_tokens == 18
    assert generator.payloads[0]["stream"] is False


def test_ollama_generation_empty_response() -> None:
    generator = FakeOllamaAnswerGenerator({"model": "qwen3:14b", "message": {"content": "  "}})

    with pytest.raises(EmptyModelResponseError):
        generator.generate(AnswerGenerationRequest(prompt=make_prompt(), model="qwen3:14b"))


def test_ollama_generation_does_not_require_openai_api_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    generator = FakeOllamaAnswerGenerator({"model": "qwen3:14b", "message": {"content": "Answer [E1]"}})

    answer = generator.generate(AnswerGenerationRequest(prompt=make_prompt(), model="qwen3:14b"))

    assert answer.cited_evidence_ids == ["E1"]


def test_openai_generation_remains_compatible() -> None:
    client = FakeClient(make_response("Answer [E1]"))

    answer = AnswerGenerator(provider="openai", client=client).generate(AnswerGenerationRequest(prompt=make_prompt(), model="gpt-test"))

    assert answer.answer_text == "Answer [E1]"
    assert client.responses.calls[0]["model"] == "gpt-test"


def test_ollama_generation_provider_error_is_sanitized() -> None:
    class ErrorGenerator(AnswerGenerator):
        def _post_ollama_chat(self, payload: dict[str, object]) -> dict[str, object]:
            raise URLError("secret local path")

    with pytest.raises(AnswerGenerationError, match=OLLAMA_CONNECTION_ERROR):
        ErrorGenerator(provider="ollama", base_url="http://localhost").generate(
            AnswerGenerationRequest(prompt=make_prompt(), model="qwen3:14b")
        )
