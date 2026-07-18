from __future__ import annotations

from src.chunking.models import ChunkQualityStatus, ChunkingConfig, content_hash, stable_chunk_id
from src.chunking.validator import estimate_tokens, validate_chunk


def test_token_estimate_is_deterministic() -> None:
    text = "胶粘剂 ASTM D1002 3.5 MPa"

    assert estimate_tokens(text) == estimate_tokens(text)


def test_empty_chunks_are_invalid() -> None:
    report = validate_chunk("", 1, 1, ChunkingConfig())

    assert report.quality_status == ChunkQualityStatus.INVALID
    assert "empty_content" in report.flags


def test_too_short_chunks_are_warning() -> None:
    report = validate_chunk("短内容", 1, 1, ChunkingConfig())

    assert report.quality_status == ChunkQualityStatus.WARNING
    assert "too_short" in report.flags


def test_stable_hashes_and_ids() -> None:
    digest = content_hash("content")

    assert digest == content_hash("content")
    assert digest != content_hash("changed")
    assert stable_chunk_id("doc", "section", 1, digest) == stable_chunk_id("doc", "section", 1, digest)
