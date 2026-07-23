from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.indexing.rebuild_service import IndexRebuildService, sanitize_rebuild_error
from src.services.document_service import DocumentCategory, DocumentRecord
from src.vector_index.models import VectorIndexBuildSummary


def make_document(document_id: str, *, enabled: bool = True) -> DocumentRecord:
    return DocumentRecord(
        id=document_id,
        file_name=f"{document_id}.pdf",
        relative_path=f"uploaded/{document_id}.pdf",
        category=DocumentCategory.UNCATEGORIZED,
        file_size_bytes=1,
        modified_at="2026-01-01T00:00:00+00:00",
        file_hash=f"hash-{document_id}",
        page_count=1,
        total_character_count=100,
        parse_status="SUCCESS",
        discovered_at="2026-01-01T00:00:00+00:00",
        last_seen_at="2026-01-01T00:00:00+00:00",
        last_parsed_at=None,
        is_enabled=enabled,
        notes=None,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )


@dataclass(frozen=True)
class FakeChunkResult:
    total_chunks: int


@dataclass(frozen=True)
class FakeEmbeddingSummary:
    failed_chunks: int = 0


class FakeProvider:
    def provider_name(self) -> str:
        return "mock"

    def model_name(self) -> str:
        return "mock-model"


class FakeDocumentService:
    def __init__(self, documents: list[DocumentRecord], *, fail_parse: bool = False) -> None:
        self.documents = documents
        self.fail_parse = fail_parse
        self.parsed: list[str] = []

    def list_documents(self) -> list[DocumentRecord]:
        return self.documents

    def parse_document(self, document: DocumentRecord) -> object:
        if self.fail_parse:
            raise RuntimeError("parse failed C:\\secret\\document.pdf")
        self.parsed.append(document.id)
        return object()


class FakeStructureService:
    def __init__(self) -> None:
        self.detected: list[str] = []

    def detect_structure(self, document: DocumentRecord, parsed_document: object, overwrite_manual: bool = False) -> object:
        self.detected.append(document.id)
        return object()


class FakeChunkService:
    def __init__(self, chunks_per_document: int = 2) -> None:
        self.chunks_per_document = chunks_per_document
        self.built = 0

    def build_chunks_for_document(self, parsed_document: object, overwrite_manual: bool = False) -> FakeChunkResult:
        self.built += 1
        return FakeChunkResult(self.chunks_per_document)


class FakeEmbeddingService:
    def __init__(self, *, failed_chunks: int = 0, raise_error: bool = False) -> None:
        self.provider = FakeProvider()
        self.failed_chunks = failed_chunks
        self.raise_error = raise_error
        self.generated: list[str] = []

    def generate_for_document(self, document_id: str, include_stale: bool = True) -> FakeEmbeddingSummary:
        if self.raise_error:
            raise RuntimeError("sk-secret embedding failed")
        self.generated.append(document_id)
        return FakeEmbeddingSummary(self.failed_chunks)


class FakeIndexService:
    def __init__(self, *, failed: int = 0, raise_error: bool = False) -> None:
        self.failed = failed
        self.raise_error = raise_error
        self.called = False
        self.received_document_ids: tuple[str, ...] = ()

    def index_documents(self, document_ids: list[str]) -> VectorIndexBuildSummary:
        self.called = True
        self.received_document_ids = tuple(document_ids)
        if self.raise_error:
            raise RuntimeError("vector store write failed C:\\private\\chroma")
        return VectorIndexBuildSummary(
            collection_name="mock_collection",
            total_embeddings=4,
            indexed=4 - self.failed,
            skipped_valid=0,
            reindexed_stale=0,
            deleted_orphans=0,
            failed=self.failed,
        )

    def indexed_document_ids(self, document_ids: list[str]) -> set[str]:
        if self.failed:
            return set()
        return set(document_ids)


class FakeIndexStateService:
    def __init__(self) -> None:
        self.marked_fresh = 0
        self.calls: list[str] = []

    def mark_index_fresh(self) -> None:
        self.calls.append("fresh")
        self.marked_fresh += 1


def make_service(
    documents: list[DocumentRecord],
    *,
    document_service: FakeDocumentService | None = None,
    embedding_service: FakeEmbeddingService | None = None,
    index_service: FakeIndexService | None = None,
    index_state_service: FakeIndexStateService | None = None,
) -> tuple[IndexRebuildService, FakeDocumentService, FakeEmbeddingService, FakeIndexService, FakeIndexStateService]:
    docs = document_service or FakeDocumentService(documents)
    embeddings = embedding_service or FakeEmbeddingService()
    index = index_service or FakeIndexService()
    state = index_state_service or FakeIndexStateService()
    service = IndexRebuildService(
        document_service=docs,
        structure_service=FakeStructureService(),
        chunk_service=FakeChunkService(),
        embedding_service=embeddings,
        index_service=index,
        index_state_service=state,
    )
    return service, docs, embeddings, index, state


def test_successful_rebuild_returns_structured_metrics_and_marks_fresh() -> None:
    service, _, embeddings, index, state = make_service([make_document("doc1"), make_document("doc2")])

    result = service.rebuild()

    assert result.success is True
    assert result.total_documents_discovered == 2
    assert result.eligible_documents == 2
    assert result.successfully_indexed_documents == 2
    assert result.total_chunks == 4
    assert result.embedding_model == "mock-model"
    assert result.collection_name == "mock_collection"
    assert result.index_marked_fresh is True
    assert embeddings.generated == ["doc1", "doc2"]
    assert index.called is True
    assert state.marked_fresh == 1


def test_failed_rebuild_leaves_index_stale_and_does_not_write_index() -> None:
    service, _, _, index, state = make_service(
        [make_document("doc1")],
        document_service=FakeDocumentService([make_document("doc1")], fail_parse=True),
    )

    result = service.rebuild()

    assert result.success is False
    assert result.index_marked_fresh is False
    assert result.errors
    assert index.called is False
    assert state.marked_fresh == 0


def test_mark_fresh_is_not_called_before_successful_index_completion() -> None:
    service, _, _, index, state = make_service([make_document("doc1")], index_service=FakeIndexService(raise_error=True))

    result = service.rebuild()

    assert result.success is False
    assert index.called is True
    assert state.calls == []


def test_progress_callback_receives_ordered_stage_events() -> None:
    service, _, _, _, _ = make_service([make_document("doc1")])
    stages: list[str] = []

    service.rebuild(progress_callback=lambda event: stages.append(event.stage))

    assert stages[0] == "inspect"
    assert "prepare" in stages
    assert "parse" in stages
    assert "embed" in stages
    assert stages[-1] == "complete"


def test_service_works_without_callback() -> None:
    service, _, _, _, _ = make_service([make_document("doc1")])

    result = service.rebuild()

    assert result.success is True


def test_sanitized_errors_do_not_expose_absolute_paths_or_secrets() -> None:
    assert "C:\\" not in sanitize_rebuild_error(RuntimeError("failed at C:\\private\\file.pdf"))
    assert "sk-secret" not in sanitize_rebuild_error(RuntimeError("sk-secret failed"))


def test_no_eligible_documents_does_not_call_embedding_or_index_and_does_not_mark_fresh() -> None:
    service, _, embeddings, index, state = make_service([make_document("doc1", enabled=False)])

    result = service.rebuild()

    assert result.success is False
    assert result.warnings == ("No eligible documents available for indexing.",)
    assert embeddings.generated == []
    assert index.called is False
    assert state.marked_fresh == 0


def test_embedding_failure_does_not_mark_fresh_or_write_index() -> None:
    service, _, _, index, state = make_service([make_document("doc1")], embedding_service=FakeEmbeddingService(raise_error=True))

    result = service.rebuild()

    assert result.success is False
    assert index.called is False
    assert state.marked_fresh == 0


def test_vector_store_write_failure_does_not_mark_fresh() -> None:
    service, _, _, index, state = make_service([make_document("doc1")], index_service=FakeIndexService(failed=1))

    result = service.rebuild()

    assert result.success is False
    assert index.called is True
    assert state.marked_fresh == 0
    assert result.index_summary is not None


def test_disabled_documents_are_skipped_for_pipeline_preparation() -> None:
    service, docs, embeddings, index, _ = make_service([make_document("enabled"), make_document("disabled", enabled=False)])

    result = service.rebuild()

    assert result.eligible_documents == 1
    assert result.skipped_documents == 1
    assert docs.parsed == ["enabled"]
    assert embeddings.generated == ["enabled"]
    assert index.received_document_ids == ("enabled",)


def test_failed_document_count_and_chunk_totals_are_reported() -> None:
    service, _, _, _, _ = make_service(
        [make_document("doc1")],
        embedding_service=FakeEmbeddingService(failed_chunks=1),
    )

    result = service.rebuild()

    assert result.success is False
    assert result.failed_documents == 1
    assert result.total_chunks == 2


def test_result_indexed_count_uses_actual_indexed_document_ids() -> None:
    class PartiallyIndexedService(FakeIndexService):
        def indexed_document_ids(self, document_ids: list[str]) -> set[str]:
            return {document_ids[0]}

    service, _, _, _, _ = make_service(
        [make_document("doc1"), make_document("doc2")],
        index_service=PartiallyIndexedService(),
    )

    result = service.rebuild()

    assert result.success is False
    assert result.eligible_documents == 2
    assert result.successfully_indexed_documents == 0
    assert result.index_marked_fresh is False
    assert result.errors[0].stage == "index"
