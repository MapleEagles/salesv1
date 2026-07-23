from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.database import connect_database, initialize_database
from src.indexing.index_state import IndexStateService
from src.indexing.rebuild_service import IndexRebuildService
from src.services.document_service import DocumentCategory, DocumentRecord
from src.vector_index.active_collection import ActiveCollectionProvider, normalize_managed_collection_name
from src.vector_index.models import VectorIndexBuildSummary, VectorValidationReport


def make_document(document_id: str, *, enabled: bool = True) -> DocumentRecord:
    return DocumentRecord(
        id=document_id,
        file_name=f"{document_id}.pdf",
        relative_path=f"{document_id}.pdf",
        category=DocumentCategory.TECHNICAL,
        file_size_bytes=1,
        modified_at="2026-01-01T00:00:00+00:00",
        file_hash=f"hash-{document_id}",
        page_count=1,
        total_character_count=10,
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
            raise RuntimeError("parse failed")
        self.parsed.append(document.id)
        return object()


class FakeStructureService:
    def detect_structure(self, document: DocumentRecord, parsed_document: object, overwrite_manual: bool = False) -> object:
        return object()


class FakeChunkService:
    def build_chunks_for_document(self, parsed_document: object, overwrite_manual: bool = False) -> FakeChunkResult:
        return FakeChunkResult(1)


class FakeEmbeddingService:
    def __init__(self) -> None:
        self.provider = FakeProvider()

    def generate_for_document(self, document_id: str, include_stale: bool = True) -> FakeEmbeddingSummary:
        return FakeEmbeddingSummary()


class NamedMemoryVectorStore:
    def __init__(self, active_name: str = "active_old") -> None:
        self.collection_name = active_name
        self.collections: dict[str, set[str]] = {active_name: {"old_doc"}}
        self.deleted: list[str] = []
        self.fail_delete: set[str] = set()

    def create_collection(self, collection_name: str) -> None:
        self.collections.setdefault(collection_name, set())

    def delete_collection(self, collection_name: str) -> None:
        if collection_name in self.fail_delete:
            raise RuntimeError("cleanup failed")
        self.deleted.append(collection_name)
        self.collections.pop(collection_name, None)

    def list_collection_names(self) -> list[str]:
        return sorted(self.collections)


class FakeIndexService:
    def __init__(
        self,
        vector_store: NamedMemoryVectorStore,
        *,
        failed: int = 0,
        validation_valid: bool = True,
        actual_docs: set[str] | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.failed = failed
        self.validation_valid = validation_valid
        self.actual_docs = actual_docs
        self.received_collections: list[str] = []

    def index_documents_to_collection(self, document_ids: list[str], collection_name: str) -> VectorIndexBuildSummary:
        self.received_collections.append(collection_name)
        self.vector_store.collections.setdefault(collection_name, set()).update(document_ids[: max(len(document_ids) - self.failed, 0)])
        return VectorIndexBuildSummary(collection_name, len(document_ids), max(len(document_ids) - self.failed, 0), 0, 0, 0, self.failed)

    def indexed_record_count(self, collection_name: str) -> int:
        return len(self.vector_store.collections.get(collection_name, set()))

    def indexed_document_ids_for_collection(self, document_ids: list[str], collection_name: str) -> set[str]:
        if self.actual_docs is not None:
            return self.actual_docs
        return set(self.vector_store.collections.get(collection_name, set())) & set(document_ids)

    def validate_collection(self, collection_name: str, expected_document_ids: list[str], expected_embedding_count: int) -> VectorValidationReport:
        if self.validation_valid:
            return VectorValidationReport([], [], [], [], [], [], [])
        return VectorValidationReport([], ["missing"], [], [], [], [], [])


class FakeActiveCollectionProvider:
    def __init__(self, active_name: str = "active_old", *, fail_activate: bool = False) -> None:
        self.active_name = active_name
        self.previous_name: str | None = None
        self.generation = 7
        self.fail_activate = fail_activate
        self.activated: list[str] = []
        self.names = iter(("adhesive_documents_v_20260723010101000000_abcd1234", "adhesive_documents_v_20260723010102000000_abcd1234"))

    def get_active_collection_name(self) -> str | None:
        return self.active_name

    def allocate_staging_collection_name(self) -> str:
        return next(self.names)

    def activate_collection(self, collection_name: str, status: str = "active") -> object:
        if self.fail_activate:
            raise RuntimeError("activation failed")
        self.previous_name = self.active_name
        self.active_name = collection_name
        self.generation += 1
        self.activated.append(collection_name)
        return type(
            "State",
            (),
            {
                "active_collection_name": self.active_name,
                "previous_collection_name": self.previous_name,
                "active_generation": self.generation,
            },
        )()

    def protected_collection_names(self) -> set[str]:
        return {name for name in (self.active_name, self.previous_name) if name}


class FakeIndexStateService:
    def mark_index_fresh(self) -> None:
        raise AssertionError("Atomic rebuild should mark fresh through active pointer activation.")


def make_rebuild_service(
    documents: list[DocumentRecord],
    *,
    index_service: FakeIndexService | None = None,
    active_provider: FakeActiveCollectionProvider | None = None,
    document_service: FakeDocumentService | None = None,
) -> tuple[IndexRebuildService, FakeIndexService, FakeActiveCollectionProvider, NamedMemoryVectorStore]:
    store = index_service.vector_store if index_service else NamedMemoryVectorStore()
    active = active_provider or FakeActiveCollectionProvider()
    index = index_service or FakeIndexService(store)
    service = IndexRebuildService(
        document_service=document_service or FakeDocumentService(documents),
        structure_service=FakeStructureService(),
        chunk_service=FakeChunkService(),
        embedding_service=FakeEmbeddingService(),
        index_service=index,
        index_state_service=FakeIndexStateService(),
        active_collection_provider=active,
    )
    return service, index, active, store


def test_active_collection_fields_created_and_migration_is_idempotent(tmp_path: Path) -> None:
    database_path = tmp_path / "db.sqlite"

    initialize_database(database_path)
    initialize_database(database_path)

    with connect_database(database_path) as connection:
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(index_state)").fetchall()}
    assert {"active_collection_name", "previous_collection_name", "active_generation", "activated_at", "rebuild_status"} <= columns


def test_legacy_collection_becomes_initial_active_without_rebuild(tmp_path: Path) -> None:
    provider = ActiveCollectionProvider(tmp_path / "db.sqlite")

    state = provider.initialize_legacy_active_collection("legacy_collection", lambda name: name == "legacy_collection")

    assert state.active_collection_name == "legacy_collection"
    assert state.active_generation == 0
    assert IndexStateService(tmp_path / "db.sqlite").get_index_status().active_collection_name == "legacy_collection"


def test_activate_collection_records_previous_and_generation_transactionally(tmp_path: Path) -> None:
    provider = ActiveCollectionProvider(tmp_path / "db.sqlite")
    provider.initialize_legacy_active_collection("old_collection", lambda name: True)

    state = provider.activate_collection("adhesive_documents_v_20260723010101000000_abcd1234", "fresh")

    assert state.active_collection_name == "adhesive_documents_v_20260723010101000000_abcd1234"
    assert state.previous_collection_name == "old_collection"
    assert state.active_generation == 1
    assert IndexStateService(tmp_path / "db.sqlite").get_index_status().stale is False


def test_staging_collection_name_is_valid_and_unique() -> None:
    assert normalize_managed_collection_name("adhesive documents v 1") == "adhesive_documents_v_1"
    provider = FakeActiveCollectionProvider()

    assert provider.allocate_staging_collection_name() != provider.allocate_staging_collection_name()


def test_successful_atomic_rebuild_writes_staging_and_activates_once() -> None:
    service, index, active, store = make_rebuild_service([make_document("doc1"), make_document("doc2")])

    result = service.rebuild()

    assert result.success is True
    assert index.received_collections == [result.staging_collection]
    assert result.previous_active_collection == "active_old"
    assert result.activated_collection == result.staging_collection
    assert active.activated == [result.staging_collection]
    assert store.collections["active_old"] == {"old_doc"}
    assert store.collections[result.activated_collection or ""] == {"doc1", "doc2"}
    assert result.activation_success is True
    assert result.active_generation == 8


def test_failure_after_partial_staging_write_preserves_active_and_cleans_staging() -> None:
    store = NamedMemoryVectorStore()
    index = FakeIndexService(store, failed=1)
    service, _, active, _ = make_rebuild_service([make_document("doc1"), make_document("doc2")], index_service=index)

    result = service.rebuild()

    assert result.success is False
    assert active.active_name == "active_old"
    assert store.collections["active_old"] == {"old_doc"}
    assert result.staging_collection not in store.collections
    assert result.abandoned_staging_cleaned is True
    assert result.index_marked_fresh is False


def test_validation_failure_blocks_activation_and_preserves_active() -> None:
    store = NamedMemoryVectorStore()
    index = FakeIndexService(store, validation_valid=False)
    service, _, active, _ = make_rebuild_service([make_document("doc1")], index_service=index)

    result = service.rebuild()

    assert result.success is False
    assert result.errors[0].stage == "validate"
    assert active.active_name == "active_old"
    assert result.staging_collection not in store.collections


def test_activation_failure_preserves_old_pointer_and_deletes_staging() -> None:
    active = FakeActiveCollectionProvider(fail_activate=True)
    service, _, _, store = make_rebuild_service([make_document("doc1")], active_provider=active)

    result = service.rebuild()

    assert result.success is False
    assert active.active_name == "active_old"
    assert result.staging_collection not in store.collections
    assert result.activation_success is False


def test_cleanup_failure_after_success_keeps_new_active_and_reports_warning() -> None:
    service, _, active, store = make_rebuild_service([make_document("doc1")])
    obsolete = "adhesive_documents_v_20200101000000000000_old"
    store.collections[obsolete] = {"old"}
    store.fail_delete.add(obsolete)

    result = service.rebuild()

    assert result.success is True
    assert active.active_name == result.activated_collection
    assert result.cleanup_warnings
    assert obsolete in store.collections


def test_zero_eligible_documents_activates_empty_index() -> None:
    service, index, active, store = make_rebuild_service([make_document("disabled", enabled=False)])

    result = service.rebuild()

    assert result.success is True
    assert index.received_collections == [result.staging_collection]
    assert active.active_name == result.activated_collection
    assert store.collections[result.activated_collection or "missing"] == set()
    assert result.expected_documents == 0
    assert result.actual_vector_records == 0


def test_concurrency_guard_rejects_second_rebuild() -> None:
    service, _, _, _ = make_rebuild_service([make_document("doc1")])
    service._rebuild_in_progress = True

    result = service.rebuild()

    assert result.success is False
    assert result.errors[0].stage == "guard"
