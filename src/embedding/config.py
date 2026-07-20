from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingConfig:
    provider: str = "openai"
    model_name: str = "text-embedding-3-small"
    batch_size: int = 64
    retry_count: int = 3
    timeout_seconds: float = 30.0


def get_embedding_config() -> EmbeddingConfig:
    return EmbeddingConfig(
        provider=os.getenv("EMBEDDING_PROVIDER", "openai"),
        model_name=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small") or "text-embedding-3-small",
        batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "64")),
        retry_count=int(os.getenv("EMBEDDING_RETRY_COUNT", "3")),
        timeout_seconds=float(os.getenv("EMBEDDING_TIMEOUT_SECONDS", "30")),
    )
