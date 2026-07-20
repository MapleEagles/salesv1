from __future__ import annotations

import os
import time

from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError

from src.embedding.config import EmbeddingConfig, get_embedding_config


class OpenAIEmbeddingProvider:
    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self.config = config or get_embedding_config()
        api_key = os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(api_key=api_key, timeout=self.config.timeout_seconds) if api_key else None

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        if self.client is None:
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        for attempt in range(self.config.retry_count):
            try:
                response = self.client.embeddings.create(model=self.config.model_name, input=texts)
                return [tuple(float(value) for value in item.embedding) for item in response.data]
            except (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError, TimeoutError, OSError) as exc:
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
