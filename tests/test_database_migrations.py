from __future__ import annotations

import sqlite3
from pathlib import Path

from src.database import MIGRATIONS, connect_database, initialize_database


def list_tables(database_path: Path) -> set[str]:
    with connect_database(database_path) as connection:
        rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    return {row["name"] for row in rows}


def test_initialize_database_creates_chunk_embeddings_for_old_database(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "old.db"
    database_path.parent.mkdir(parents=True)

    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                file_name TEXT NOT NULL,
                relative_path TEXT NOT NULL UNIQUE,
                category TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                modified_at TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                page_count INTEGER,
                total_character_count INTEGER,
                parse_status TEXT NOT NULL,
                discovered_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                last_parsed_at TEXT,
                is_enabled INTEGER NOT NULL DEFAULT 1,
                notes TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO documents (
                id,
                file_name,
                relative_path,
                category,
                file_size_bytes,
                modified_at,
                file_hash,
                parse_status,
                discovered_at,
                last_seen_at,
                created_at,
                updated_at
            )
            VALUES (
                'doc-1',
                'legacy.pdf',
                'legacy.pdf',
                'uncategorized',
                128,
                '2026-01-01T00:00:00+00:00',
                'abc',
                'not_parsed',
                '2026-01-01T00:00:00+00:00',
                '2026-01-01T00:00:00+00:00',
                '2026-01-01T00:00:00+00:00',
                '2026-01-01T00:00:00+00:00'
            )
            """
        )
        connection.commit()

    initialize_database(database_path)

    assert "chunk_embeddings" in list_tables(database_path)
    with connect_database(database_path) as connection:
        row = connection.execute("SELECT file_name FROM documents WHERE id = ?", ("doc-1",)).fetchone()

    assert row["file_name"] == "legacy.pdf"


def test_initialize_database_records_migrations_and_is_idempotent(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"

    initialize_database(database_path)
    initialize_database(database_path)

    with connect_database(database_path) as connection:
        migration_count = connection.execute(
            "SELECT COUNT(*) AS count FROM schema_migrations"
        ).fetchone()["count"]
        chunk_embedding_migration = connection.execute(
            "SELECT name FROM schema_migrations WHERE name = ?",
            ("0004_create_chunk_embeddings",),
        ).fetchone()
        index_state_migration = connection.execute(
            "SELECT name FROM schema_migrations WHERE name = ?",
            ("0005_create_index_state",),
        ).fetchone()
        chat_history_migration = connection.execute(
            "SELECT name FROM schema_migrations WHERE name = ?",
            ("0006_create_chat_history",),
        ).fetchone()

    assert migration_count == len(MIGRATIONS)
    assert chunk_embedding_migration["name"] == "0004_create_chunk_embeddings"
    assert index_state_migration["name"] == "0005_create_index_state"
    assert chat_history_migration["name"] == "0006_create_chat_history"


def test_initialize_database_repairs_missing_chunk_embeddings_table(tmp_path: Path) -> None:
    database_path = tmp_path / "database" / "test.db"

    initialize_database(database_path)
    with connect_database(database_path) as connection:
        connection.execute("DROP TABLE chunk_embeddings")
        connection.commit()

    initialize_database(database_path)

    assert "chunk_embeddings" in list_tables(database_path)
