from __future__ import annotations

from pathlib import Path

from src.database import connect_database
from src.retrieval.models import RetrievalResult, RetrievalValidationReport
from src.vector_index.models import EmbeddingProfile


class RetrievalValidator:
    def __init__(self, database_path: Path, profile: EmbeddingProfile) -> None:
        self.database_path = database_path
        self.profile = profile

    def validate(self, result: RetrievalResult) -> RetrievalValidationReport:
        chunk_ids = [chunk.chunk_id for chunk in result.chunks]
        duplicate_results = sorted({chunk_id for chunk_id in chunk_ids if chunk_ids.count(chunk_id) > 1})
        existing_chunks, existing_documents, existing_sections = self._existing_sources(chunk_ids)
        missing_chunk_ids = sorted(set(chunk_ids) - existing_chunks)
        missing_documents = sorted({chunk.document_id for chunk in result.chunks if chunk.document_id not in existing_documents})
        missing_sections = sorted({chunk.section_id for chunk in result.chunks if chunk.section_id not in existing_sections})
        score_range_errors = [chunk.chunk_id for chunk in result.chunks if chunk.similarity_score < 0 or chunk.similarity_score > 1 or chunk.raw_distance < 0]
        invalid_ranking_order = self._ranking_errors(result)
        profile_mismatches: list[str] = []
        diagnostics = result.diagnostics
        if diagnostics.active_provider and diagnostics.active_provider != self.profile.provider:
            profile_mismatches.append("provider")
        if diagnostics.active_model and diagnostics.active_model != self.profile.model:
            profile_mismatches.append("model")
        if diagnostics.active_dimension and diagnostics.active_dimension != self.profile.dimension:
            profile_mismatches.append("dimension")
        return RetrievalValidationReport(
            missing_chunk_ids=missing_chunk_ids,
            missing_documents=missing_documents,
            missing_sections=missing_sections,
            score_range_errors=score_range_errors,
            duplicate_results=duplicate_results,
            invalid_ranking_order=invalid_ranking_order,
            profile_mismatches=profile_mismatches,
        )

    def _existing_sources(self, chunk_ids: list[str]) -> tuple[set[str], set[str], set[str]]:
        if not chunk_ids:
            return set(), set(), set()
        placeholders = ", ".join("?" for _ in chunk_ids)
        with connect_database(self.database_path) as connection:
            rows = connection.execute(
                f"""
                SELECT k.id AS chunk_id, d.id AS document_id, s.id AS section_id
                FROM knowledge_chunks k
                LEFT JOIN documents d ON d.id = k.document_id
                LEFT JOIN document_sections s ON s.id = k.section_id
                WHERE k.id IN ({placeholders})
                """,
                chunk_ids,
            ).fetchall()
        return (
            {row["chunk_id"] for row in rows},
            {row["document_id"] for row in rows if row["document_id"]},
            {row["section_id"] for row in rows if row["section_id"]},
        )

    def _ranking_errors(self, result: RetrievalResult) -> list[str]:
        ordered = sorted(result.chunks, key=lambda item: (-item.similarity_score, item.document_id, item.section_id, item.chunk_id))
        expected_ranks = list(range(1, len(result.chunks) + 1))
        if list(result.chunks) == ordered and [chunk.rank for chunk in result.chunks] == expected_ranks:
            return []
        return [chunk.chunk_id for chunk in result.chunks]
