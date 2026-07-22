from __future__ import annotations

from pathlib import Path

from src.database import initialize_database
from src.indexing.index_state import IndexStateService


def test_default_index_status_is_fresh(tmp_path: Path) -> None:
    service = IndexStateService(tmp_path / "database" / "test.db")

    status = service.get_index_status()

    assert status.stale is False
    assert status.reason is None


def test_mark_stale_persists_reason(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"
    service = IndexStateService(database_path)

    status = service.mark_index_stale("documents_uploaded")
    reloaded = IndexStateService(database_path).get_index_status()

    assert status.stale is True
    assert reloaded.stale is True
    assert reloaded.reason == "documents_uploaded"
    assert reloaded.changed_at is not None


def test_mark_fresh_records_last_indexed_at(tmp_path: Path) -> None:
    service = IndexStateService(tmp_path / "database" / "test.db")
    service.mark_index_stale("documents_uploaded")

    status = service.mark_index_fresh()

    assert status.stale is False
    assert status.reason is None
    assert status.changed_at is None
    assert status.last_indexed_at is not None


def test_app_restart_simulation_reads_stale_state(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"
    IndexStateService(database_path).mark_index_stale("document_deleted")

    restarted = IndexStateService(database_path)

    assert restarted.is_index_stale() is True
    assert restarted.get_index_status().reason == "document_deleted"


def test_database_initialization_creates_index_state_table(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"

    initialize_database(database_path)

    assert IndexStateService(database_path).get_index_status().stale is False
