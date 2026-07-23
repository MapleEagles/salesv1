from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Callable

from src.embedding.embedding_service import EmbeddingService
from src.indexing.index_state import IndexStateService
from src.services.chunk_service import ChunkService
from src.services.document_service import DocumentRecord, DocumentService
from src.services.structure_service import StructureService
from src.vector_index.index_service import IndexService
from src.vector_index.models import VectorIndexBuildSummary


ProgressCallback = Callable[["IndexRebuildProgress"], None]


@dataclass(frozen=True)
class IndexRebuildRequest:
    force: bool = False


@dataclass(frozen=True)
class IndexRebuildProgress:
    stage: str
    message: str
    completed: int | None = None
    total: int | None = None
    percent: float | None = None


@dataclass(frozen=True)
class IndexRebuildError:
    stage: str
    message: str
    document_id: str | None = None


@dataclass(frozen=True)
class IndexRebuildResult:
    success: bool
    started_at: str
    completed_at: str
    elapsed_seconds: float
    total_documents_discovered: int
    eligible_documents: int
    skipped_documents: int
    successfully_indexed_documents: int
    failed_documents: int
    total_chunks: int
    embedding_provider: str
    embedding_model: str
    collection_name: str | None
    warnings: tuple[str, ...]
    errors: tuple[IndexRebuildError, ...]
    index_marked_fresh: bool
    index_summary: VectorIndexBuildSummary | None = None


class IndexRebuildService:
    def __init__(
        self,
        document_service: DocumentService,
        structure_service: StructureService,
        chunk_service: ChunkService,
        embedding_service: EmbeddingService,
        index_service: IndexService,
        index_state_service: IndexStateService,
    ) -> None:
        self.document_service = document_service
        self.structure_service = structure_service
        self.chunk_service = chunk_service
        self.embedding_service = embedding_service
        self.index_service = index_service
        self.index_state_service = index_state_service

    def rebuild(
        self,
        request: IndexRebuildRequest | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> IndexRebuildResult:
        _ = request or IndexRebuildRequest()
        started_at = utc_now_iso()
        start_time = datetime.now(UTC)
        warnings: list[str] = []
        errors: list[IndexRebuildError] = []
        total_chunks = 0
        collection_name: str | None = None
        index_summary: VectorIndexBuildSummary | None = None
        documents: list[DocumentRecord] = []
        eligible_documents: list[DocumentRecord] = []
        successfully_indexed_documents = 0

        self._emit(progress_callback, "inspect", "Inspecting document library.", percent=0.05)
        try:
            documents = self.document_service.list_documents()
            eligible_documents = [document for document in documents if document.is_enabled]
        except (RuntimeError, sqlite3.DatabaseError) as exc:
            errors.append(IndexRebuildError("inspect", sanitize_rebuild_error(exc)))
            return self._result(started_at, start_time, documents, eligible_documents, 0, 0, None, warnings, errors, False, None)

        skipped_documents = len(documents) - len(eligible_documents)
        if not eligible_documents:
            warnings.append("No eligible documents available for indexing.")
            self._emit(progress_callback, "complete", "No eligible documents available for indexing.", percent=1.0)
            return self._result(started_at, start_time, documents, eligible_documents, skipped_documents, 0, None, warnings, errors, False, None)

        self._emit(progress_callback, "prepare", "Preparing eligible documents.", completed=0, total=len(eligible_documents), percent=0.12)
        for index, document in enumerate(eligible_documents, start=1):
            try:
                self._emit(
                    progress_callback,
                    "parse",
                    f"Parsing and structuring {document.file_name}.",
                    completed=index - 1,
                    total=len(eligible_documents),
                    percent=0.15 + 0.35 * ((index - 1) / len(eligible_documents)),
                )
                parsed_document = self.document_service.parse_document(document)
                self.structure_service.detect_structure(document, parsed_document, overwrite_manual=False)
                chunk_result = self.chunk_service.build_chunks_for_document(parsed_document, overwrite_manual=False)
                total_chunks += chunk_result.total_chunks
                self._emit(
                    progress_callback,
                    "embed",
                    f"Generating embeddings for {document.file_name}.",
                    completed=index - 1,
                    total=len(eligible_documents),
                    percent=0.50 + 0.25 * ((index - 1) / len(eligible_documents)),
                )
                embedding_summary = self.embedding_service.generate_for_document(document.id, include_stale=True)
                if embedding_summary.failed_chunks:
                    errors.append(
                        IndexRebuildError(
                            "embed",
                            f"Embedding generation failed for {embedding_summary.failed_chunks} chunk(s).",
                            document.id,
                        )
                    )
            except (RuntimeError, ValueError, OSError, sqlite3.DatabaseError) as exc:
                errors.append(IndexRebuildError("document", sanitize_rebuild_error(exc), document.id))

        if errors:
            self._emit(progress_callback, "failed", "Rebuild failed before writing the vector index.", percent=1.0)
            return self._result(
                started_at,
                start_time,
                documents,
                eligible_documents,
                skipped_documents,
                total_chunks,
                collection_name,
                warnings,
                errors,
                False,
                index_summary,
            )

        try:
            self._emit(progress_callback, "index", "Writing vector index.", percent=0.85)
            eligible_document_ids = [document.id for document in eligible_documents]
            index_summary = self.index_service.index_documents(eligible_document_ids)
            collection_name = index_summary.collection_name
            if index_summary.failed:
                errors.append(IndexRebuildError("index", f"Vector index failed to write {index_summary.failed} vector(s)."))
                return self._result(
                    started_at,
                    start_time,
                    documents,
                    eligible_documents,
                    skipped_documents,
                    total_chunks,
                    collection_name,
                    warnings,
                    errors,
                    False,
                    index_summary,
                    successfully_indexed_documents,
                )
            successfully_indexed_document_ids = self.index_service.indexed_document_ids(eligible_document_ids)
            successfully_indexed_documents = len(successfully_indexed_document_ids)
            missing_indexed_documents = sorted(set(eligible_document_ids) - successfully_indexed_document_ids)
            if missing_indexed_documents:
                errors.append(IndexRebuildError("index", "Vector index is incomplete for one or more eligible documents."))
                return self._result(
                    started_at,
                    start_time,
                    documents,
                    eligible_documents,
                    skipped_documents,
                    total_chunks,
                    collection_name,
                    warnings,
                    errors,
                    False,
                    index_summary,
                    successfully_indexed_documents,
                )
            self._emit(progress_callback, "finalize", "Finalizing index state.", percent=0.95)
            self.index_state_service.mark_index_fresh()
        except (RuntimeError, sqlite3.DatabaseError) as exc:
            errors.append(IndexRebuildError("index", sanitize_rebuild_error(exc)))
            return self._result(
                started_at,
                start_time,
                documents,
                eligible_documents,
                skipped_documents,
                total_chunks,
                collection_name,
                warnings,
                errors,
                False,
                index_summary,
                successfully_indexed_documents,
            )

        self._emit(progress_callback, "complete", "Vector index rebuild completed.", percent=1.0)
        return self._result(
            started_at,
            start_time,
            documents,
            eligible_documents,
            skipped_documents,
            total_chunks,
            collection_name,
            warnings,
            errors,
            True,
            index_summary,
            successfully_indexed_documents,
        )

    def _result(
        self,
        started_at: str,
        start_time: datetime,
        documents: list[DocumentRecord],
        eligible_documents: list[DocumentRecord],
        skipped_documents: int,
        total_chunks: int,
        collection_name: str | None,
        warnings: list[str],
        errors: list[IndexRebuildError],
        index_marked_fresh: bool,
        index_summary: VectorIndexBuildSummary | None,
        successfully_indexed_documents: int = 0,
    ) -> IndexRebuildResult:
        completed_at = utc_now_iso()
        elapsed_seconds = max(0.0, (datetime.now(UTC) - start_time).total_seconds())
        success = not errors and index_marked_fresh
        return IndexRebuildResult(
            success=success,
            started_at=started_at,
            completed_at=completed_at,
            elapsed_seconds=elapsed_seconds,
            total_documents_discovered=len(documents),
            eligible_documents=len(eligible_documents),
            skipped_documents=skipped_documents,
            successfully_indexed_documents=successfully_indexed_documents if success else 0,
            failed_documents=len({error.document_id for error in errors if error.document_id}),
            total_chunks=index_summary.total_embeddings if success and index_summary else total_chunks,
            embedding_provider=self.embedding_service.provider.provider_name(),
            embedding_model=self.embedding_service.provider.model_name(),
            collection_name=collection_name,
            warnings=tuple(warnings),
            errors=tuple(errors),
            index_marked_fresh=index_marked_fresh,
            index_summary=index_summary,
        )

    def _emit(
        self,
        progress_callback: ProgressCallback | None,
        stage: str,
        message: str,
        completed: int | None = None,
        total: int | None = None,
        percent: float | None = None,
    ) -> None:
        if progress_callback:
            progress_callback(IndexRebuildProgress(stage, message, completed, total, percent))


def sanitize_rebuild_error(exc: BaseException) -> str:
    raw = str(exc).strip().splitlines()[0] if str(exc).strip() else "Vector index rebuild failed."
    if looks_like_absolute_path(raw) or "sk-" in raw:
        return "Vector index rebuild failed. Check the application logs for details."
    return raw[:240]


def looks_like_absolute_path(message: str) -> bool:
    return ":\\" in message or ":/" in message or message.startswith(("/", "\\\\"))


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()
