from __future__ import annotations

import time
from typing import Any

from src.embedding.config import (
    MISSING_OPENAI_API_KEY_MESSAGE,
    EmbeddingConfig,
    get_embedding_config,
    resolve_openai_api_key,
)


class OpenAIEmbeddingProvider:
    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self.config = config or get_embedding_config()
        self.api_key_resolution = resolve_openai_api_key()
        api_key = self.api_key_resolution.secret_value()
        self.client = self._make_client(api_key) if api_key else None

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        if self.client is None:
            raise RuntimeError(MISSING_OPENAI_API_KEY_MESSAGE)
        for attempt in range(self.config.retry_count):
            try:
                response = self.client.embeddings.create(model=self.config.model_name, input=texts)
                return [tuple(float(value) for value in item.embedding) for item in response.data]
            except self._retryable_errors() as exc:
                if attempt + 1 >= self.config.retry_count:
                    raise RuntimeError("OpenAI embedding request failed after retries.") from exc
                time.sleep(min(2**attempt, 8))
        raise RuntimeError("OpenAI embedding request failed.")

    def dimension(self) -> int:
        if self.config.model_name == "text-embedding-3-small":
            return 1536
        return 0

    def model_name(self) -> str:
        return self.config.model_name

    def provider_name(self) -> str:
        return "openai"

    def _make_client(self, api_key: str) -> Any:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai is required for OpenAI embeddings.") from exc
        return OpenAI(api_key=api_key, timeout=self.config.timeout_seconds)

    def _retryable_errors(self) -> tuple[type[BaseException], ...]:
        try:
            from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
        except ImportError:
            return (TimeoutError, OSError)
        return (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError, TimeoutError, OSError)
