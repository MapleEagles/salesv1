from __future__ import annotations

from typing import Protocol


class EmbeddingProvider(Protocol):
    def embed(self, text: str) -> tuple[float, ...]:
        ...

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        ...

    def dimension(self) -> int:
        ...

    def model_name(self) -> str:
        ...

    def provider_name(self) -> str:
        ...
