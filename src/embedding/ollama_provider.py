from __future__ import annotations

import json
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.embedding.config import EmbeddingConfig, get_embedding_config


OLLAMA_CONNECTION_ERROR = "无法连接本地 Ollama，请确认 Ollama 已启动。"


class OllamaEmbeddingProvider:
    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self.config = config or get_embedding_config()
        self._dimension = 0

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        payload = {"model": self.config.model_name, "input": texts}
        last_error: BaseException | None = None
        for attempt in range(self.config.retry_count):
            try:
                response = self._post_json("/api/embed", payload)
                embeddings = _extract_embeddings(response)
                if len(embeddings) != len(texts):
                    raise RuntimeError("Ollama returned the wrong number of embeddings.")
                vectors = [tuple(float(value) for value in embedding) for embedding in embeddings]
                if vectors:
                    self._dimension = len(vectors[0])
                    if any(len(vector) != self._dimension for vector in vectors):
                        raise RuntimeError("Ollama returned embeddings with inconsistent dimensions.")
                return vectors
            except (TimeoutError, URLError) as exc:
                last_error = exc
                if attempt + 1 >= self.config.retry_count:
                    raise RuntimeError(OLLAMA_CONNECTION_ERROR) from exc
                time.sleep(min(2**attempt, 8))
            except HTTPError as exc:
                last_error = exc
                if exc.code == 404:
                    raise RuntimeError(f"Ollama embedding model was not found: {self.config.model_name}") from exc
                if attempt + 1 >= self.config.retry_count:
                    raise RuntimeError("Ollama embedding request failed after retries.") from exc
                time.sleep(min(2**attempt, 8))
            except json.JSONDecodeError as exc:
                raise RuntimeError("Ollama embedding response was not valid JSON.") from exc
        raise RuntimeError("Ollama embedding request failed.") from last_error

    def dimension(self) -> int:
        return self._dimension

    def model_name(self) -> str:
        return self.config.model_name

    def provider_name(self) -> str:
        return "ollama"

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.config.base_url}{path}"
        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=self.config.timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))


def _extract_embeddings(response: dict[str, Any]) -> list[list[float]]:
    embeddings = response.get("embeddings")
    if isinstance(embeddings, list):
        return embeddings
    embedding = response.get("embedding")
    if isinstance(embedding, list):
        return [embedding]
    raise RuntimeError("Ollama embedding response did not include embeddings.")
