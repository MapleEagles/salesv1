from __future__ import annotations

from pathlib import Path

from src.database import connect_database
from src.vector_index.active_collection import is_managed_collection_name
from src.vector_index.config import build_collection_name
from src.vector_index.models import EmbeddingProfile
from src.vector_index.models import VectorValidationReport
from src.vector_index.vector_store import VectorStore


class VectorIndexValidator:
    def __init__(
        self,
        database_path: Path,
        vector_store: VectorStore,
        profile: EmbeddingProfile,
        base_collection_name: str,
    ) -> None:
        self.database_path = database_path
        self.vector_store = vector_store
        self.profile = profile
        self.base_collection_name = base_collection_name

    def validate(self) -> VectorValidationReport:
        statistics = self.vector_store.statistics()
        metadata_by_chunk_id = statistics.metadata_by_chunk_id
        expected = self._expected_embedding_metadata()
        duplicate_vectors = self._duplicate_indexed_chunks()
        missing_vectors = sorted(set(expected) - set(metadata_by_chunk_id))
        orphan_vectors = sorted(set(metadata_by_chunk_id) - set(expected))
        dimension_mismatches: list[str] = []
        provider_mismatches: list[str] = []
        model_mismatches: list[str] = []
        collection_identity_mismatches: list[str] = []
        expected_collection_name = build_collection_name(
            self.base_collection_name,
            self.profile.provider,
            self.profile.model,
            self.profile.dimension,
        )

        for chunk_id, expected_metadata in expected.items():
            actual_metadata = metadata_by_chunk_id.get(chunk_id)
            if actual_metadata is None:
                continue
            if int(actual_metadata.get("dimension", 0)) != int(expected_metadata["dimension"]):
                dimension_mismatches.append(chunk_id)
            if actual_metadata.get("provider") != expected_metadata["provider"]:
                provider_mismatches.append(chunk_id)
            if actual_metadata.get("model") != expected_metadata["model"]:
                model_mismatches.append(chunk_id)
            if statistics.collection_name != expected_collection_name and not is_managed_collection_name(statistics.collection_name):
                collection_identity_mismatches.append(chunk_id)

        return VectorValidationReport(
            duplicate_vectors=duplicate_vectors,
            missing_vectors=missing_vectors,
            dimension_mismatches=dimension_mismatches,
            orphan_vectors=orphan_vectors,
            provider_mismatches=provider_mismatches,
            model_mismatches=model_mismatches,
            collection_identity_mismatches=collection_identity_mismatches,
        )

    def _expected_embedding_metadata(self) -> dict[str, dict[str, str | int]]:
        with connect_database(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT chunk_id, provider, model_name, embedding_dimension
                FROM chunk_embeddings
                WHERE provider = ? AND model_name = ? AND embedding_dimension = ?
                """
                ,
                (self.profile.provider, self.profile.model, self.profile.dimension),
            ).fetchall()
        return {
            row["chunk_id"]: {
                "provider": row["provider"],
                "model": row["model_name"],
                "dimension": row["embedding_dimension"],
            }
            for row in rows
        }

    def _duplicate_indexed_chunks(self) -> list[str]:
        by_fingerprint: dict[str, list[str]] = {}
        for chunk_id, metadata in self.vector_store.statistics().metadata_by_chunk_id.items():
            fingerprint = metadata.get("vector_fingerprint")
            if not fingerprint:
                continue
            by_fingerprint.setdefault(str(fingerprint), []).append(chunk_id)
        duplicates: list[str] = []
        for chunk_ids in by_fingerprint.values():
            if len(chunk_ids) > 1:
                duplicates.extend(chunk_ids)
        return sorted(duplicates)
