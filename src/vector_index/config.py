from __future__ import annotations

import os
import re
import hashlib
from dataclasses import dataclass
from pathlib import Path


CHROMA_COLLECTION_NAME_MAX_LENGTH = 512


@dataclass(frozen=True)
class VectorIndexConfig:
    base_collection_name: str = "adhesive_engineer_chunks"
    batch_size: int = 256
    distance_metric: str = "cosine"


def get_vector_index_config() -> VectorIndexConfig:
    return VectorIndexConfig(
        base_collection_name=os.getenv("VECTOR_INDEX_COLLECTION", "adhesive_engineer_chunks") or "adhesive_engineer_chunks",
        batch_size=int(os.getenv("VECTOR_INDEX_BATCH_SIZE", "256")),
        distance_metric=os.getenv("VECTOR_INDEX_DISTANCE_METRIC", "cosine") or "cosine",
    )


def get_vector_index_path(chroma_dir: Path) -> Path:
    return chroma_dir


def build_collection_name(
    base_name: str,
    provider: str,
    model_name: str,
    dimension: int,
    max_length: int = CHROMA_COLLECTION_NAME_MAX_LENGTH,
) -> str:
    identity = f"{base_name}__{provider}__{model_name}__{dimension}"
    normalized = normalize_collection_name(identity)
    if len(normalized) <= max_length:
        return normalized

    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    suffix = f"__{digest}"
    prefix = normalized[: max_length - len(suffix)].strip("_-.")
    return f"{prefix}{suffix}"


def normalize_collection_name(value: str) -> str:
    normalized = value.lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized)
    normalized = normalized.strip("_-.")
    return normalized or "vector_collection"
