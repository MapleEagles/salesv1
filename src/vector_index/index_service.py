from __future__ import annotations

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
    VectorIndexSyncStatus,
    VectorMetadata,
    VectorRecord,
    VectorSearchResult,
)
from src.vector_index.vector_store import VectorStore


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

    def indexed_document_ids(self, document_ids: Sequence[str]) -> set[str]:
        expected = set(document_ids)
        metadata_by_chunk_id = self.vector_store.statistics().metadata_by_chunk_id
        return {
            str(metadata["document_id"])
            for metadata in metadata_by_chunk_id.values()
            if metadata.get("document_id") in expected
        }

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
    ) -> VectorIndexBuildSummary:
        self.initialize()
        self.vector_store.create_index()
        records = self._records_from_rows(rows)
        metadata_by_chunk_id = self.vector_store.statistics().metadata_by_chunk_id
        to_index: list[VectorRecord] = []
        skipped_valid = reindexed_stale = 0
        for record in records:
            metadata = metadata_by_chunk_id.get(record.chunk_id)
            if metadata is None:
                if not stale_only:
                    to_index.append(record)
            elif self._is_stale(record, metadata):
                to_index.append(record)
                reindexed_stale += 1
            else:
                skipped_valid += 1

        indexed = 0
        failed = 0
        for start in range(0, len(to_index), self.config.batch_size):
            batch = to_index[start : start + self.config.batch_size]
            fresh = [record for record in batch if record.chunk_id not in metadata_by_chunk_id]
            stale = [record for record in batch if record.chunk_id in metadata_by_chunk_id]
            try:
                indexed += self.vector_store.index_embeddings(fresh)
                for record in stale:
                    self.vector_store.update_embedding(record)
                    indexed += 1
            except RuntimeError:
                failed += len(batch)
                continue

        deleted_orphans = 0
        if delete_orphans and failed == 0:
            deleted_orphans = self._delete_removed_vectors_for_records(records)

        return VectorIndexBuildSummary(
            collection_name=self.vector_store.statistics().collection_name,
            total_embeddings=len(records),
            indexed=indexed,
            skipped_valid=skipped_valid,
            reindexed_stale=reindexed_stale,
            deleted_orphans=deleted_orphans,
            failed=failed,
        )

    def _delete_removed_vectors_for_records(self, records: list[VectorRecord]) -> int:
        embeddings = {record.chunk_id for record in records}
        indexed_ids = set(self.vector_store.statistics().metadata_by_chunk_id)
        return self.vector_store.delete_embeddings(sorted(indexed_ids - embeddings))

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
