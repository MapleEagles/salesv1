from __future__ import annotations

import logging
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from src.database import connect_database, initialize_database
from src.embedding.models import decode_embedding
from src.vector_index.config import VectorIndexConfig
from src.vector_index.models import (
    EmbeddingProfile,
    LegacyCollectionStatus,
    VectorIndexBuildSummary,
    VectorIndexNotReadyError,
    VectorIndexStatistics,
    VectorValidationReport,
    VectorIndexSyncStatus,
    VectorMetadata,
    VectorRecord,
    VectorSearchResult,
)
from src.vector_index.vector_store import VectorStore

logger = logging.getLogger(__name__)


class IndexService:
    def __init__(
        self,
        database_path: Path,
        vector_store: VectorStore,
        profile: EmbeddingProfile,
        config: VectorIndexConfig | None = None,
    ) -> None:
        self.database_path = database_path
        self.vector_store = vector_store
        self.profile = profile
        self.config = config or VectorIndexConfig()

    def initialize(self) -> None:
        initialize_database(self.database_path)

    def index_document(self, document_id: str) -> VectorIndexBuildSummary:
        return self._index_embeddings(self._embedding_rows(document_id=document_id), delete_orphans=False)

    def index_all_documents(self) -> VectorIndexBuildSummary:
        return self._index_embeddings(self._embedding_rows(), delete_orphans=True)

    def index_documents(self, document_ids: Sequence[str]) -> VectorIndexBuildSummary:
        return self._index_embeddings(self._embedding_rows(document_ids=document_ids), delete_orphans=True)

    def index_documents_to_collection(
        self,
        document_ids: Sequence[str],
        collection_name: str,
    ) -> VectorIndexBuildSummary:
        logger.info(
            "IndexService index_documents_to_collection start: collection=%s document_count=%s document_ids=%s",
            collection_name,
            len(document_ids),
            list(document_ids),
        )
        return self._index_embeddings(
            self._embedding_rows(document_ids=document_ids),
            delete_orphans=True,
            collection_name=collection_name,
            force_all=True,
        )

    def index_all_to_collection(self, collection_name: str) -> VectorIndexBuildSummary:
        return self._index_embeddings(
            self._embedding_rows(),
            delete_orphans=True,
            collection_name=collection_name,
            force_all=True,
        )

    def rebuild_stale(self) -> VectorIndexBuildSummary:
        return self._index_embeddings(self._embedding_rows(), delete_orphans=True, stale_only=True)

    def delete_removed_vectors(self) -> int:
        embeddings = {record.chunk_id for record in self._records_from_rows(self._embedding_rows())}
        indexed_ids = set(self.vector_store.statistics().metadata_by_chunk_id)
        return self.vector_store.delete_embeddings(sorted(indexed_ids - embeddings))

    def sync_status(self) -> VectorIndexSyncStatus:
        self.initialize()
        rows = self._embedding_rows()
        records = self._records_from_rows(rows)
        statistics = self.vector_store.statistics()
        indexed = missing = stale = 0
        metadata_by_chunk_id = statistics.metadata_by_chunk_id
        for record in records:
            metadata = metadata_by_chunk_id.get(record.chunk_id)
            if metadata is None:
                missing += 1
            elif self._is_stale(record, metadata):
                stale += 1
            else:
                indexed += 1
        record_ids = {record.chunk_id for record in records}
        orphan = len(set(metadata_by_chunk_id) - record_ids)
        return VectorIndexSyncStatus(
            base_collection_name=self.config.base_collection_name,
            collection_name=statistics.collection_name,
            provider=self.profile.provider,
            model=self.profile.model,
            dimension=self.profile.dimension,
            distance_metric=self.config.distance_metric,
            persistence_path=str(getattr(self.vector_store, "persist_directory", "")),
            total_embeddings=len(records),
            indexed=indexed,
            missing=missing,
            stale=stale,
            orphan=orphan,
        )

    def search(self, embedding: tuple[float, ...], top_k: int) -> list[VectorSearchResult]:
        if not self.vector_store.collection_exists():
            raise VectorIndexNotReadyError("Active vector collection has not been built yet. Build or migrate the index first.")
        if len(embedding) != self.profile.dimension:
            raise RuntimeError(
                f"Query embedding dimension {len(embedding)} does not match active collection dimension {self.profile.dimension}."
            )
        return self.vector_store.search(embedding, top_k)

    def count(self) -> int:
        return self.vector_store.count()

    def statistics(self) -> VectorIndexStatistics:
        return self.vector_store.statistics()

    def refresh_profile_dimension(self, dimension: int) -> None:
        if dimension <= 0 or dimension == self.profile.dimension:
            return
        self.profile = EmbeddingProfile(
            provider=self.profile.provider,
            model=self.profile.model,
            dimension=dimension,
        )
        update_store_profile = getattr(self.vector_store, "update_profile", None)
        if callable(update_store_profile):
            update_store_profile(self.profile)
        logger.info(
            "IndexService profile dimension refreshed: provider=%s model=%s dimension=%s",
            self.profile.provider,
            self.profile.model,
            self.profile.dimension,
        )

    def eligible_chunk_count(self, document_ids: Sequence[str]) -> int:
        if not document_ids:
            return 0
        placeholders = ", ".join("?" for _ in document_ids)
        with connect_database(self.database_path) as connection:
            row = connection.execute(
                f"""
                SELECT COUNT(k.id) AS count
                FROM knowledge_chunks k
                JOIN documents d ON d.id = k.document_id
                WHERE k.document_id IN ({placeholders}) AND d.is_enabled = 1
                """,
                list(document_ids),
            ).fetchone()
        return int(row["count"] or 0)

    def current_profile_embedding_count(self, document_ids: Sequence[str]) -> int:
        return len(self._embedding_rows(document_ids=document_ids))

    def indexed_document_ids(self, document_ids: Sequence[str]) -> set[str]:
        return self.indexed_document_ids_for_collection(document_ids, self.vector_store.collection_name)

    def indexed_document_ids_for_collection(self, document_ids: Sequence[str], collection_name: str) -> set[str]:
        expected = set(document_ids)
        metadata_by_chunk_id = self.vector_store.statistics_for_collection(collection_name).metadata_by_chunk_id
        return {
            str(metadata["document_id"])
            for metadata in metadata_by_chunk_id.values()
            if metadata.get("document_id") in expected
        }

    def indexed_record_count(self, collection_name: str) -> int:
        return self.vector_store.count_collection(collection_name)

    def validate_collection(
        self,
        collection_name: str,
        expected_document_ids: Sequence[str],
        expected_embedding_count: int,
    ) -> VectorValidationReport:
        logger.info(
            "validate_collection input: collection=%s expected_document_count=%s expected_document_ids=%s expected_embedding_count=%s",
            collection_name,
            len(expected_document_ids),
            list(expected_document_ids),
            expected_embedding_count,
        )
        expected_records = self._records_from_rows(self._embedding_rows(document_ids=expected_document_ids))
        expected_chunk_ids = {record.chunk_id for record in expected_records}
        statistics = self.vector_store.statistics_for_collection(collection_name)
        metadata_by_chunk_id = statistics.metadata_by_chunk_id
        missing_vectors = sorted(expected_chunk_ids - set(metadata_by_chunk_id))
        orphan_vectors = sorted(set(metadata_by_chunk_id) - expected_chunk_ids)
        disabled_document_ids = set(expected_document_ids) - {document["id"] for document in self._enabled_documents(expected_document_ids)}
        unexpected_disabled = sorted(
            str(metadata.get("document_id"))
            for metadata in metadata_by_chunk_id.values()
            if metadata.get("document_id") in disabled_document_ids
        )
        dimension_mismatches: list[str] = []
        provider_mismatches: list[str] = []
        model_mismatches: list[str] = []
        malformed_metadata: list[str] = []
        expected_by_chunk_id = {record.chunk_id: record for record in expected_records}
        for chunk_id, record in expected_by_chunk_id.items():
            metadata = metadata_by_chunk_id.get(chunk_id)
            if metadata is None:
                continue
            for field in ("chunk_id", "document_id", "provider", "model", "content_hash", "dimension"):
                if field not in metadata:
                    malformed_metadata.append(chunk_id)
                    break
            if int(metadata.get("dimension", 0)) != len(record.embedding):
                dimension_mismatches.append(chunk_id)
            if metadata.get("provider") != record.provider:
                provider_mismatches.append(chunk_id)
            if metadata.get("model") != record.model:
                model_mismatches.append(chunk_id)
        record_count_mismatch = ["record_count"] if statistics.total_vectors != expected_embedding_count else []
        report = VectorValidationReport(
            duplicate_vectors=[],
            missing_vectors=missing_vectors,
            dimension_mismatches=sorted(set(dimension_mismatches)),
            orphan_vectors=sorted(set(orphan_vectors + unexpected_disabled + record_count_mismatch)),
            provider_mismatches=sorted(set(provider_mismatches)),
            model_mismatches=sorted(set(model_mismatches)),
            collection_identity_mismatches=[] if statistics.collection_name == collection_name else ["collection_name"],
        )
        logger.info(
            "validate_collection output: collection=%s expected_records=%s stored_vectors=%s is_valid=%s missing=%s orphan=%s dimension_mismatch=%s provider_mismatch=%s model_mismatch=%s",
            collection_name,
            len(expected_records),
            statistics.total_vectors,
            report.is_valid,
            len(report.missing_vectors),
            len(report.orphan_vectors),
            len(report.dimension_mismatches),
            len(report.provider_mismatches),
            len(report.model_mismatches),
        )
        return report

    def legacy_status(self) -> LegacyCollectionStatus:
        legacy_name = self.config.base_collection_name
        active_name = self.vector_store.collection_name
        if legacy_name == active_name or not self.vector_store.collection_exists(legacy_name):
            return LegacyCollectionStatus(legacy_name, active_name, False, False, False, False, None, 0, self.vector_store.count())

        legacy_statistics = self.vector_store.statistics_for_collection(legacy_name)
        active_statistics = self.vector_store.statistics()
        providers = {provider for provider in legacy_statistics.provider_counts if provider}
        models = {model for model in legacy_statistics.model_counts if model}
        dimensions = {dimension for dimension in legacy_statistics.dimension_counts if dimension}
        profile_complete = len(providers) == 1 and len(models) == 1 and len(dimensions) == 1
        profile_matches_active = (
            profile_complete
            and next(iter(providers)) == self.profile.provider
            and next(iter(models)) == self.profile.model
            and next(iter(dimensions)) == self.profile.dimension
        )
        expected_records = self._records_from_rows(self._embedding_rows())
        expected_ids = {record.chunk_id for record in expected_records}
        destination_ids = set(active_statistics.metadata_by_chunk_id)
        migration_verified = (
            profile_matches_active
            and legacy_statistics.total_vectors == len(expected_records)
            and active_statistics.total_vectors == legacy_statistics.total_vectors
            and destination_ids == expected_ids
            and all(not self._is_stale(record, active_statistics.metadata_by_chunk_id.get(record.chunk_id, {})) for record in expected_records)
        )
        blocked_reason = None
        if not profile_complete:
            blocked_reason = "Legacy collection has mixed or incomplete provider/model/dimension metadata."
        elif not profile_matches_active:
            blocked_reason = "Legacy collection profile does not match the active embedding profile."
        elif not migration_verified and active_statistics.total_vectors:
            blocked_reason = "Active collection exists but migration verification is not complete."
        return LegacyCollectionStatus(
            legacy_collection_name=legacy_name,
            active_collection_name=active_name,
            detected=True,
            profile_complete=profile_complete,
            profile_matches_active=profile_matches_active,
            migration_verified=migration_verified,
            blocked_reason=blocked_reason,
            source_count=legacy_statistics.total_vectors,
            destination_count=active_statistics.total_vectors,
        )

    def migrate_legacy_collection(self) -> LegacyCollectionStatus:
        status = self.legacy_status()
        if not status.detected:
            raise RuntimeError("Legacy collection was not detected.")
        if not status.profile_complete or not status.profile_matches_active:
            raise RuntimeError(status.blocked_reason or "Legacy collection cannot be migrated automatically.")
        self.index_all_documents()
        migrated_status = self.legacy_status()
        if not migrated_status.migration_verified:
            raise RuntimeError("Legacy migration did not pass verification.")
        return migrated_status

    def remove_migrated_legacy_collection(self) -> bool:
        status = self.legacy_status()
        if not status.migration_verified:
            raise RuntimeError("Legacy collection removal is blocked until migration verification succeeds.")
        self.vector_store.delete_collection(status.legacy_collection_name)
        return True

    def _index_embeddings(
        self,
        rows: list[sqlite3.Row],
        delete_orphans: bool,
        stale_only: bool = False,
        collection_name: str | None = None,
        force_all: bool = False,
    ) -> VectorIndexBuildSummary:
        self.initialize()
        target_collection_name = collection_name or self.vector_store.collection_name
        if collection_name:
            self._create_collection(target_collection_name)
        else:
            self.vector_store.create_index()
        records = self._records_from_rows(rows)
        logger.info(
            "IndexService embedding rows loaded: collection=%s source_rows=%s records=%s delete_orphans=%s stale_only=%s force_all=%s",
            target_collection_name,
            len(rows),
            len(records),
            delete_orphans,
            stale_only,
            force_all,
        )
        metadata_by_chunk_id = self.vector_store.statistics_for_collection(target_collection_name).metadata_by_chunk_id
        to_index: list[VectorRecord] = []
        skipped_valid = reindexed_stale = 0
        for record in records:
            metadata = metadata_by_chunk_id.get(record.chunk_id)
            if force_all:
                to_index.append(record)
            elif metadata is None:
                if not stale_only:
                    to_index.append(record)
            elif self._is_stale(record, metadata):
                to_index.append(record)
                reindexed_stale += 1
            else:
                skipped_valid += 1

        indexed = 0
        failed = 0
        logger.info(
            "IndexService vector write candidates: collection=%s to_index=%s skipped_valid=%s reindexed_stale=%s existing_vectors=%s",
            target_collection_name,
            len(to_index),
            skipped_valid,
            reindexed_stale,
            len(metadata_by_chunk_id),
        )
        for start in range(0, len(to_index), self.config.batch_size):
            batch = to_index[start : start + self.config.batch_size]
            fresh = [record for record in batch if record.chunk_id not in metadata_by_chunk_id]
            stale = [record for record in batch if record.chunk_id in metadata_by_chunk_id]
            try:
                fresh_written = self._index_records(fresh, target_collection_name)
                indexed += fresh_written
                for record in stale:
                    self._update_record(record, target_collection_name)
                    indexed += 1
                logger.info(
                    "IndexService Chroma upsert count: collection=%s batch_start=%s fresh=%s stale=%s written=%s",
                    target_collection_name,
                    start,
                    len(fresh),
                    len(stale),
                    fresh_written + len(stale),
                )
            except RuntimeError:
                failed += len(batch)
                logger.info(
                    "IndexService Chroma upsert failed: collection=%s batch_start=%s batch_size=%s",
                    target_collection_name,
                    start,
                    len(batch),
                )
                continue

        deleted_orphans = 0
        if delete_orphans and failed == 0:
            deleted_orphans = self._delete_removed_vectors_for_records(records, target_collection_name)

        return VectorIndexBuildSummary(
            collection_name=target_collection_name,
            total_embeddings=len(records),
            indexed=indexed,
            skipped_valid=skipped_valid,
            reindexed_stale=reindexed_stale,
            deleted_orphans=deleted_orphans,
            failed=failed,
        )

    def _delete_removed_vectors_for_records(self, records: list[VectorRecord], collection_name: str | None = None) -> int:
        target_collection_name = collection_name or self.vector_store.collection_name
        embeddings = {record.chunk_id for record in records}
        indexed_ids = set(self.vector_store.statistics_for_collection(target_collection_name).metadata_by_chunk_id)
        return self._delete_records(sorted(indexed_ids - embeddings), target_collection_name)

    def _create_collection(self, collection_name: str) -> None:
        try:
            self.vector_store.create_collection(collection_name)
        except AttributeError:
            self.vector_store.create_index()

    def _index_records(self, records: list[VectorRecord], collection_name: str) -> int:
        try:
            return self.vector_store.index_embeddings(records, collection_name)
        except TypeError:
            return self.vector_store.index_embeddings(records)

    def _update_record(self, record: VectorRecord, collection_name: str) -> None:
        try:
            self.vector_store.update_embedding(record, collection_name)
        except TypeError:
            self.vector_store.update_embedding(record)

    def _delete_records(self, chunk_ids: list[str], collection_name: str) -> int:
        try:
            return self.vector_store.delete_embeddings(chunk_ids, collection_name)
        except TypeError:
            return self.vector_store.delete_embeddings(chunk_ids)

    def _enabled_documents(self, document_ids: Sequence[str]) -> list[sqlite3.Row]:
        if not document_ids:
            return []
        placeholders = ", ".join("?" for _ in document_ids)
        with connect_database(self.database_path) as connection:
            return connection.execute(
                f"SELECT id FROM documents WHERE id IN ({placeholders}) AND is_enabled = 1",
                list(document_ids),
            ).fetchall()

    def _embedding_rows(
        self,
        document_id: str | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> list[sqlite3.Row]:
        if document_id is not None and document_ids is not None:
            raise ValueError("Use either document_id or document_ids, not both.")
        clauses = []
        parameters: list[object] = []
        if document_id:
            clauses.append("k.document_id = ?")
            parameters.append(document_id)
        if document_ids is not None:
            if not document_ids:
                return []
            placeholders = ", ".join("?" for _ in document_ids)
            clauses.append(f"k.document_id IN ({placeholders})")
            parameters.extend(document_ids)
        clauses.append("d.is_enabled = 1")
        clauses.extend(["e.provider = ?", "e.model_name = ?", "e.embedding_dimension = ?"])
        parameters.extend([self.profile.provider, self.profile.model, self.profile.dimension])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with connect_database(self.database_path) as connection:
            return connection.execute(
                f"""
                SELECT
                    e.chunk_id,
                    e.provider,
                    e.model_name,
                    e.embedding_dimension,
                    e.embedding_blob,
                    e.content_hash AS embedding_hash,
                    k.content_hash AS chunk_hash,
                    k.document_id,
                    k.section_id,
                    k.title AS chunk_title,
                    k.start_page,
                    k.end_page,
                    d.file_name,
                    s.title AS section_title
                FROM chunk_embeddings e
                JOIN knowledge_chunks k ON k.id = e.chunk_id
                JOIN documents d ON d.id = k.document_id
                LEFT JOIN document_sections s ON s.id = k.section_id
                {where}
                ORDER BY d.file_name COLLATE NOCASE, k.chunk_order
                """,
                parameters,
            ).fetchall()

    def _records_from_rows(self, rows: list[sqlite3.Row]) -> list[VectorRecord]:
        records: list[VectorRecord] = []
        for row in rows:
            embedding = decode_embedding(row["embedding_blob"])
            metadata: VectorMetadata = {
                "document_id": row["document_id"],
                "file_name": row["file_name"],
                "section_id": row["section_id"],
                "section_title": row["section_title"] or "",
                "chunk_title": row["chunk_title"] or "",
                "start_page": row["start_page"],
                "end_page": row["end_page"],
                "page_range": f"{row['start_page']}-{row['end_page']}",
            }
            records.append(
                VectorRecord(
                    chunk_id=row["chunk_id"],
                    embedding=embedding,
                    provider=row["provider"],
                    model=row["model_name"],
                    content_hash=row["embedding_hash"],
                    metadata=metadata,
                )
            )
        return records

    def _is_stale(self, record: VectorRecord, metadata: VectorMetadata) -> bool:
        return (
            metadata.get("content_hash") != record.content_hash
            or metadata.get("provider") != record.provider
            or metadata.get("model") != record.model
            or int(metadata.get("dimension", 0)) != len(record.embedding)
        )

    def _dominant_value(self, values: list[str]) -> str:
        if not values:
            return ""
        counts = {value: values.count(value) for value in set(values)}
        return max(counts, key=counts.get)
