from __future__ import annotations

import sqlite3

from src.embedding.models import decode_embedding


def validate_embedding_blob(blob: bytes, expected_dimension: int) -> bool:
    try:
        return len(decode_embedding(blob)) == expected_dimension
    except ValueError:
        return False


def validate_embedding_row(
    row: sqlite3.Row,
    expected_dimension: int,
    chunk_content_hash: str,
) -> list[str]:
    flags: list[str] = []
    if row["embedding_dimension"] != expected_dimension:
        flags.append("dimension_mismatch")
    if row["content_hash"] != chunk_content_hash:
        flags.append("stale_hash")
    if not validate_embedding_blob(row["embedding_blob"], row["embedding_dimension"]):
        flags.append("invalid_blob")
    return flags
