from __future__ import annotations

import sqlite3
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Callable

from src.embedding.dimensions import latest_embedding_dimension
from src.embedding.embedding_service import EmbeddingService
from src.indexing.index_state import IndexStateService
from src.services.chunk_service import ChunkService
from src.services.document_service import DocumentRecord, DocumentService
from src.services.structure_service import StructureService
from src.vector_index.active_collection import ActiveCollectionProvider, is_managed_collection_name
from src.vector_index.index_service import IndexService
from src.vector_index.models import VectorIndexBuildSummary, VectorValidationReport


ProgressCallback = Callable[["IndexRebuildProgress"], None]
logger = logging.getLogger(__name__)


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
    previous_active_collection: str | None = None
    staging_collection: str | None = None
    activated_collection: str | None = None
    active_generation: int = 0
    expected_documents: int = 0
    actual_indexed_documents: int = 0
    expected_vector_records: int = 0
    actual_vector_records: int = 0
    activation_success: bool = False
    cleanup_warnings: tuple[str, ...] = ()
    abandoned_staging_cleaned: bool = False


class IndexRebuildService:
    def __init__(
        self,
        document_service: DocumentService,
        structure_service: StructureService,
        chunk_service: ChunkService,
        embedding_service: EmbeddingService,
        index_service: IndexService,
        index_state_service: IndexStateService,
        active_collection_provider: ActiveCollectionProvider | None = None,
    ) -> None:
        self.document_service = document_service
        self.structure_service = structure_service
        self.chunk_service = chunk_service
        self.embedding_service = embedding_service
        self.index_service = index_service
        self.index_state_service = index_state_service
        self.active_collection_provider = active_collection_provider
        self._rebuild_in_progress = False

    def rebuild(
        self,
        request: IndexRebuildRequest | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> IndexRebuildResult:
        _ = request or IndexRebuildRequest()
        started_at = utc_now_iso()
        start_time = datetime.now(UTC)
        if self._rebuild_in_progress:
            return self._result(
                started_at,
                start_time,
                [],
                [],
                0,
                0,
                None,
                [],
                [IndexRebuildError("guard", "A vector index rebuild is already running in this process.")],
                False,
                None,
            )
        self._rebuild_in_progress = True
        try:
            if self.active_collection_provider is None:
                return self._rebuild_in_place_legacy(started_at, start_time, progress_callback)
            return self._rebuild_atomic(started_at, start_time, progress_callback)
        finally:
            self._rebuild_in_progress = False

    def _rebuild_atomic(
        self,
        started_at: str,
        start_time: datetime,
        progress_callback: ProgressCallback | None,
    ) -> IndexRebuildResult:
        warnings: list[str] = []
        cleanup_warnings: list[str] = []
        errors: list[IndexRebuildError] = []
        documents: list[DocumentRecord] = []
        eligible_documents: list[DocumentRecord] = []
        total_chunks = 0
        index_summary: VectorIndexBuildSummary | None = None
        previous_active_collection: str | None = None
        staging_collection: str | None = None
        actual_vector_records = 0
        successfully_indexed_documents = 0
        active_generation = 0
        abandoned_staging_cleaned = False

        self._emit(progress_callback, "inspect", "Inspecting document library.", percent=0.05)
        try:
            documents = self.document_service.list_documents()
            eligible_documents = [document for document in documents if document.is_enabled]
            previous_active_collection = self.active_collection_provider.get_active_collection_name()
        except (RuntimeError, sqlite3.DatabaseError) as exc:
            errors.append(IndexRebuildError("inspect", sanitize_rebuild_error(exc)))
            return self._result(started_at, start_time, documents, eligible_documents, 0, 0, None, warnings, errors, False, None)

        skipped_documents = len(documents) - len(eligible_documents)
        if eligible_documents:
            self._emit(progress_callback, "prepare", "Preparing eligible documents.", completed=0, total=len(eligible_documents), percent=0.12)
            total_chunks = self._prepare_documents(eligible_documents, errors, progress_callback)
        else:
            warnings.append("No eligible documents available; activating an empty vector index.")

        if errors:
            self._emit(progress_callback, "failed", "Rebuild failed before staging vector writes.", percent=1.0)
            return self._result(started_at, start_time, documents, eligible_documents, skipped_documents, total_chunks, None, warnings, errors, False, None)

        try:
            eligible_document_ids = [document.id for document in eligible_documents]
            self._refresh_index_profile_dimension()
            eligible_chunk_count = self._eligible_chunk_count(eligible_document_ids)
            current_profile_embedding_count = self._current_profile_embedding_count(eligible_document_ids)
            logger.info(
                "Index rebuild eligible_document_ids: count=%s ids=%s eligible_chunks=%s current_profile_embeddings=%s",
                len(eligible_document_ids),
                eligible_document_ids,
                eligible_chunk_count,
                current_profile_embedding_count,
            )
            if eligible_chunk_count > 0 and current_profile_embedding_count == 0:
                errors.append(
                    IndexRebuildError(
                        "embed",
                        "Current embedding profile produced 0 embeddings for eligible chunks. Check embedding provider, model, and logs.",
                    )
                )
                return self._result(started_at, start_time, documents, eligible_documents, skipped_documents, total_chunks, None, warnings, errors, False, None)
            staging_collection = self.active_collection_provider.allocate_staging_collection_name()
            self._emit(progress_callback, "stage", "Creating staging vector index.", percent=0.80)
            self.index_service.vector_store.create_collection(staging_collection)
            self._emit(progress_callback, "index", "Writing vectors into staging index.", percent=0.86)
            index_summary = self.index_service.index_documents_to_collection(eligible_document_ids, staging_collection)
            logger.info(
                "Index rebuild vector write summary: collection=%s total_embeddings=%s indexed=%s failed=%s skipped_valid=%s reindexed_stale=%s",
                staging_collection,
                index_summary.total_embeddings,
                index_summary.indexed,
                index_summary.failed,
                index_summary.skipped_valid,
                index_summary.reindexed_stale,
            )
            if index_summary.failed:
                errors.append(IndexRebuildError("index", f"Vector index failed to write {index_summary.failed} vector(s)."))
                abandoned_staging_cleaned = self._cleanup_staging(staging_collection, cleanup_warnings)
                return self._result(
                    started_at,
                    start_time,
                    documents,
                    eligible_documents,
                    skipped_documents,
                    total_chunks,
                    staging_collection,
                    warnings,
                    errors,
                    False,
                    index_summary,
                    previous_active_collection=previous_active_collection,
                    staging_collection=staging_collection,
                    cleanup_warnings=cleanup_warnings,
                    abandoned_staging_cleaned=abandoned_staging_cleaned,
                )

            expected_vector_records = index_summary.total_embeddings
            actual_vector_records = self.index_service.indexed_record_count(staging_collection)
            logger.info(
                "Index rebuild expected_vector_records: collection=%s expected=%s actual=%s",
                staging_collection,
                expected_vector_records,
                actual_vector_records,
            )
            validation = self.index_service.validate_collection(staging_collection, eligible_document_ids, expected_vector_records)
            if not validation.is_valid:
                errors.append(IndexRebuildError("validate", validation_error_message(validation)))
                abandoned_staging_cleaned = self._cleanup_staging(staging_collection, cleanup_warnings)
                return self._result(
                    started_at,
                    start_time,
                    documents,
                    eligible_documents,
                    skipped_documents,
                    total_chunks,
                    staging_collection,
                    warnings,
                    errors,
                    False,
                    index_summary,
                    previous_active_collection=previous_active_collection,
                    staging_collection=staging_collection,
                    cleanup_warnings=cleanup_warnings,
                    abandoned_staging_cleaned=abandoned_staging_cleaned,
                    actual_vector_records=actual_vector_records,
                )

            successfully_indexed_document_ids = self.index_service.indexed_document_ids_for_collection(eligible_document_ids, staging_collection)
            successfully_indexed_documents = len(successfully_indexed_document_ids)
            missing_indexed_documents = sorted(set(eligible_document_ids) - successfully_indexed_document_ids)
            if missing_indexed_documents:
                errors.append(IndexRebuildError("index", "Vector index is incomplete for one or more eligible documents."))
                abandoned_staging_cleaned = self._cleanup_staging(staging_collection, cleanup_warnings)
                return self._result(
                    started_at,
                    start_time,
                    documents,
                    eligible_documents,
                    skipped_documents,
                    total_chunks,
                    staging_collection,
                    warnings,
                    errors,
                    False,
                    index_summary,
                    successfully_indexed_documents,
                    previous_active_collection,
                    staging_collection,
                    cleanup_warnings=cleanup_warnings,
                    abandoned_staging_cleaned=abandoned_staging_cleaned,
                    actual_vector_records=actual_vector_records,
                )

            self._emit(progress_callback, "activate", "Activating staged vector index.", percent=0.95)
            logger.info("Index rebuild collection activate start: collection=%s", staging_collection)
            active_state = self.active_collection_provider.activate_collection(staging_collection, "fresh")
            active_generation = active_state.active_generation
            logger.info(
                "Index rebuild collection activate complete: collection=%s generation=%s",
                staging_collection,
                active_generation,
            )
            self._cleanup_obsolete_collections(cleanup_warnings)
        except (RuntimeError, sqlite3.DatabaseError) as exc:
            errors.append(IndexRebuildError("index", sanitize_rebuild_error(exc)))
            if staging_collection:
                abandoned_staging_cleaned = self._cleanup_staging(staging_collection, cleanup_warnings)
            return self._result(
                started_at,
                start_time,
                documents,
                eligible_documents,
                skipped_documents,
                total_chunks,
                staging_collection,
                warnings,
                errors,
                False,
                index_summary,
                successfully_indexed_documents,
                previous_active_collection,
                staging_collection,
                cleanup_warnings=cleanup_warnings,
                abandoned_staging_cleaned=abandoned_staging_cleaned,
                actual_vector_records=actual_vector_records,
            )

        self._emit(progress_callback, "complete", "Vector index rebuild completed with staging activation.", percent=1.0)
        return self._result(
            started_at,
            start_time,
            documents,
            eligible_documents,
            skipped_documents,
            total_chunks,
            staging_collection,
            warnings,
            errors,
            True,
            index_summary,
            successfully_indexed_documents,
            previous_active_collection,
            staging_collection,
            staging_collection,
            active_generation,
            cleanup_warnings,
            False,
            actual_vector_records,
        )

    def _rebuild_in_place_legacy(
        self,
        started_at: str,
        start_time: datetime,
        progress_callback: ProgressCallback | None,
    ) -> IndexRebuildResult:
        warnings: list[str] = []
        errors: list[IndexRebuildError] = []
        documents: list[DocumentRecord] = []
        eligible_documents: list[DocumentRecord] = []
        total_chunks = 0
        index_summary: VectorIndexBuildSummary | None = None
        collection_name: str | None = None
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
        total_chunks = self._prepare_documents(eligible_documents, errors, progress_callback)
        if errors:
            self._emit(progress_callback, "failed", "Rebuild failed before writing the vector index.", percent=1.0)
            return self._result(started_at, start_time, documents, eligible_documents, skipped_documents, total_chunks, collection_name, warnings, errors, False, index_summary)

        try:
            self._emit(progress_callback, "index", "Writing vector index.", percent=0.85)
            eligible_document_ids = [document.id for document in eligible_documents]
            self._refresh_index_profile_dimension()
            eligible_chunk_count = self._eligible_chunk_count(eligible_document_ids)
            current_profile_embedding_count = self._current_profile_embedding_count(eligible_document_ids)
            logger.info(
                "Index rebuild eligible_document_ids: count=%s ids=%s eligible_chunks=%s current_profile_embeddings=%s",
                len(eligible_document_ids),
                eligible_document_ids,
                eligible_chunk_count,
                current_profile_embedding_count,
            )
            if eligible_chunk_count > 0 and current_profile_embedding_count == 0:
                errors.append(
                    IndexRebuildError(
                        "embed",
                        "Current embedding profile produced 0 embeddings for eligible chunks. Check embedding provider, model, and logs.",
                    )
                )
                return self._result(started_at, start_time, documents, eligible_documents, skipped_documents, total_chunks, collection_name, warnings, errors, False, index_summary)
            index_summary = self.index_service.index_documents(eligible_document_ids)
            collection_name = index_summary.collection_name
            if index_summary.failed:
                errors.append(IndexRebuildError("index", f"Vector index failed to write {index_summary.failed} vector(s)."))
                return self._result(started_at, start_time, documents, eligible_documents, skipped_documents, total_chunks, collection_name, warnings, errors, False, index_summary)
            successfully_indexed_documents = len(self.index_service.indexed_document_ids(eligible_document_ids))
            missing_indexed_documents = sorted(set(eligible_document_ids) - self.index_service.indexed_document_ids(eligible_document_ids))
            if missing_indexed_documents:
                errors.append(IndexRebuildError("index", "Vector index is incomplete for one or more eligible documents."))
                return self._result(started_at, start_time, documents, eligible_documents, skipped_documents, total_chunks, collection_name, warnings, errors, False, index_summary, successfully_indexed_documents)
            self._emit(progress_callback, "finalize", "Finalizing index state.", percent=0.95)
            self.index_state_service.mark_index_fresh()
        except (RuntimeError, sqlite3.DatabaseError) as exc:
            errors.append(IndexRebuildError("index", sanitize_rebuild_error(exc)))
            return self._result(started_at, start_time, documents, eligible_documents, skipped_documents, total_chunks, collection_name, warnings, errors, False, index_summary, successfully_indexed_documents)

        self._emit(progress_callback, "complete", "Vector index rebuild completed.", percent=1.0)
        return self._result(started_at, start_time, documents, eligible_documents, skipped_documents, total_chunks, collection_name, warnings, errors, True, index_summary, successfully_indexed_documents)

    def _prepare_documents(
        self,
        eligible_documents: list[DocumentRecord],
        errors: list[IndexRebuildError],
        progress_callback: ProgressCallback | None,
    ) -> int:
        total_chunks = 0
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
                logger.info(
                    "Index rebuild parser start: document_id=%s file_name=%s relative_path=%s",
                    document.id,
                    document.file_name,
                    document.relative_path,
                )
                parsed_document = self.document_service.parse_document(document)
                logger.info(
                    "Index rebuild parser complete: document_id=%s pages=%s characters=%s status=%s returned_type=%s",
                    document.id,
                    parsed_page_count(parsed_document),
                    parsed_character_count(parsed_document),
                    parsed_status(parsed_document),
                    type(parsed_document).__name__,
                )
                self.structure_service.detect_structure(document, parsed_document, overwrite_manual=False)
                chunk_result = self.chunk_service.build_chunks_for_document(parsed_document, overwrite_manual=False)
                total_chunks += chunk_result.total_chunks
                logger.info(
                    "Index rebuild chunk count: document_id=%s chunks=%s running_total=%s",
                    document.id,
                    chunk_result.total_chunks,
                    total_chunks,
                )
                self._emit(
                    progress_callback,
                    "embed",
                    f"Generating embeddings for {document.file_name}.",
                    completed=index - 1,
                    total=len(eligible_documents),
                    percent=0.50 + 0.25 * ((index - 1) / len(eligible_documents)),
                )
                embedding_summary = self.embedding_service.generate_for_document(document.id, include_stale=True)
                logger.info(
                    "Index rebuild embedding summary: document_id=%s requested=%s embedded=%s skipped_valid=%s failed=%s",
                    document.id,
                    getattr(embedding_summary, "requested_chunks", "unknown"),
                    getattr(embedding_summary, "embedded_chunks", "unknown"),
                    getattr(embedding_summary, "skipped_valid", "unknown"),
                    embedding_summary.failed_chunks,
                )
                if embedding_summary.failed_chunks:
                    errors.append(IndexRebuildError("embed", f"Embedding generation failed for {embedding_summary.failed_chunks} chunk(s).", document.id))
            except (RuntimeError, ValueError, OSError, sqlite3.DatabaseError) as exc:
                errors.append(IndexRebuildError("document", sanitize_rebuild_error(exc), document.id))
        return total_chunks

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
        previous_active_collection: str | None = None,
        staging_collection: str | None = None,
        activated_collection: str | None = None,
        active_generation: int = 0,
        cleanup_warnings: list[str] | None = None,
        abandoned_staging_cleaned: bool = False,
        actual_vector_records: int = 0,
    ) -> IndexRebuildResult:
        completed_at = utc_now_iso()
        elapsed_seconds = max(0.0, (datetime.now(UTC) - start_time).total_seconds())
        success = not errors and index_marked_fresh
        expected_vector_records = index_summary.total_embeddings if index_summary else total_chunks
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
            previous_active_collection=previous_active_collection,
            staging_collection=staging_collection,
            activated_collection=activated_collection,
            active_generation=active_generation,
            expected_documents=len(eligible_documents),
            actual_indexed_documents=successfully_indexed_documents if success else 0,
            expected_vector_records=expected_vector_records,
            actual_vector_records=actual_vector_records if actual_vector_records else (expected_vector_records if success else 0),
            activation_success=bool(success and activated_collection),
            cleanup_warnings=tuple(cleanup_warnings or ()),
            abandoned_staging_cleaned=abandoned_staging_cleaned,
        )

    def _cleanup_staging(self, staging_collection: str, cleanup_warnings: list[str]) -> bool:
        try:
            self.index_service.vector_store.delete_collection(staging_collection)
            return True
        except RuntimeError as exc:
            cleanup_warnings.append(sanitize_rebuild_error(exc))
            return False

    def _cleanup_obsolete_collections(self, cleanup_warnings: list[str]) -> None:
        if self.active_collection_provider is None:
            return
        protected = self.active_collection_provider.protected_collection_names()
        for collection_name in self.index_service.vector_store.list_collection_names():
            if not is_managed_collection_name(collection_name) or collection_name in protected:
                continue
            try:
                self.index_service.vector_store.delete_collection(collection_name)
            except RuntimeError as exc:
                cleanup_warnings.append(sanitize_rebuild_error(exc))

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

    def _refresh_index_profile_dimension(self) -> None:
        provider = self.embedding_service.provider.provider_name()
        model = self.embedding_service.provider.model_name()
        provider_dimension = getattr(self.embedding_service.provider, "dimension", None)
        dimension = provider_dimension() if callable(provider_dimension) else 0
        if dimension <= 0:
            database_path = getattr(self.index_service, "database_path", None)
            if database_path is None:
                return
            dimension = latest_embedding_dimension(database_path, provider, model)
        refresh_profile_dimension = getattr(self.index_service, "refresh_profile_dimension", None)
        if callable(refresh_profile_dimension):
            refresh_profile_dimension(dimension)

    def _eligible_chunk_count(self, document_ids: list[str]) -> int:
        eligible_chunk_count = getattr(self.index_service, "eligible_chunk_count", None)
        if callable(eligible_chunk_count):
            return int(eligible_chunk_count(document_ids))
        return 0

    def _current_profile_embedding_count(self, document_ids: list[str]) -> int:
        current_profile_embedding_count = getattr(self.index_service, "current_profile_embedding_count", None)
        if callable(current_profile_embedding_count):
            return int(current_profile_embedding_count(document_ids))
        return 0


def validation_error_message(report: VectorValidationReport) -> str:
    parts = []
    if report.missing_vectors:
        parts.append(f"missing vectors: {len(report.missing_vectors)}")
    if report.orphan_vectors:
        parts.append(f"unexpected vectors: {len(report.orphan_vectors)}")
    if report.dimension_mismatches:
        parts.append(f"dimension mismatches: {len(report.dimension_mismatches)}")
    if report.provider_mismatches:
        parts.append(f"provider mismatches: {len(report.provider_mismatches)}")
    if report.model_mismatches:
        parts.append(f"model mismatches: {len(report.model_mismatches)}")
    if report.collection_identity_mismatches:
        parts.append("collection identity mismatch")
    return "Staging vector index validation failed (" + ", ".join(parts or ["unknown issue"]) + ")."


def sanitize_rebuild_error(exc: BaseException) -> str:
    raw = str(exc).strip().splitlines()[0] if str(exc).strip() else "Vector index rebuild failed."
    if looks_like_absolute_path(raw) or "sk-" in raw:
        return "Vector index rebuild failed. Check the application logs for details."
    return raw[:240]


def parsed_page_count(parsed_document: object) -> object:
    summary = getattr(parsed_document, "summary", None)
    return getattr(summary, "page_count", "unknown")


def parsed_character_count(parsed_document: object) -> object:
    summary = getattr(parsed_document, "summary", None)
    return getattr(summary, "total_characters", "unknown")


def parsed_status(parsed_document: object) -> object:
    summary = getattr(parsed_document, "summary", None)
    status = getattr(summary, "parse_status", "unknown")
    return getattr(status, "value", status)


def looks_like_absolute_path(message: str) -> bool:
    return ":\\" in message or ":/" in message or message.startswith(("/", "\\\\"))


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()
