from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path


DATABASE_FILE_NAME = "adhesive_engineer.db"


SCHEMA_MIGRATIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    name TEXT PRIMARY KEY,
    applied_at TEXT NOT NULL
)
"""


DOCUMENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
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

DOCUMENT_SECTIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS document_sections (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    parent_section_id TEXT,
    title TEXT NOT NULL,
    normalized_title TEXT NOT NULL,
    level INTEGER NOT NULL,
    order_index INTEGER NOT NULL,
    start_page INTEGER NOT NULL,
    end_page INTEGER NOT NULL,
    source_type TEXT NOT NULL,
    confidence REAL,
    is_manual INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""

KNOWLEDGE_CHUNKS_SCHEMA = """
CREATE TABLE IF NOT EXISTS knowledge_chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    section_id TEXT NOT NULL,
    chunk_order INTEGER NOT NULL,
    chunk_type TEXT NOT NULL,
    title TEXT,
    content TEXT NOT NULL,
    start_page INTEGER NOT NULL,
    end_page INTEGER NOT NULL,
    character_count INTEGER NOT NULL,
    token_estimate INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    quality_status TEXT NOT NULL,
    quality_flags TEXT,
    is_manual INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(section_id, chunk_order)
)
"""

CHUNK_EMBEDDINGS_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunk_embeddings (
    id TEXT PRIMARY KEY,
    chunk_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    model_name TEXT NOT NULL,
    embedding_dimension INTEGER NOT NULL,
    embedding_blob BLOB NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(chunk_id, provider, model_name)
)
"""

INDEX_STATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS index_state (
    id TEXT PRIMARY KEY,
    stale INTEGER NOT NULL,
    reason TEXT,
    changed_at TEXT,
    last_indexed_at TEXT,
    active_collection_name TEXT,
    previous_collection_name TEXT,
    active_generation INTEGER NOT NULL DEFAULT 0,
    activated_at TEXT,
    rebuild_status TEXT
)
"""

CHAT_HISTORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    sequence_number INTEGER NOT NULL,
    metadata_json TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(conversation_id) REFERENCES chat_conversations(id) ON DELETE CASCADE,
    UNIQUE(conversation_id, sequence_number)
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_conversation_sequence
ON chat_messages(conversation_id, sequence_number, id);
"""


MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("0001_create_documents", DOCUMENTS_SCHEMA),
    ("0002_create_document_sections", DOCUMENT_SECTIONS_SCHEMA),
    ("0003_create_knowledge_chunks", KNOWLEDGE_CHUNKS_SCHEMA),
    ("0004_create_chunk_embeddings", CHUNK_EMBEDDINGS_SCHEMA),
    ("0005_create_index_state", INDEX_STATE_SCHEMA),
    ("0006_create_chat_history", CHAT_HISTORY_SCHEMA),
)


def get_database_path(database_dir: Path) -> Path:
    return database_dir / DATABASE_FILE_NAME


def connect_database(database_path: Path) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(database_path: Path) -> None:
    with connect_database(database_path) as connection:
        connection.execute(SCHEMA_MIGRATIONS_SCHEMA)
        for migration_name, migration_sql in MIGRATIONS:
            connection.executescript(migration_sql)
            connection.execute(
                """
                INSERT OR IGNORE INTO schema_migrations (name, applied_at)
                VALUES (?, ?)
                """,
                (migration_name, datetime.now(UTC).isoformat()),
            )
        _ensure_index_state_columns(connection)
        connection.commit()


def _ensure_index_state_columns(connection: sqlite3.Connection) -> None:
    existing_columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(index_state)").fetchall()
    }
    required_columns = {
        "active_collection_name": "TEXT",
        "previous_collection_name": "TEXT",
        "active_generation": "INTEGER NOT NULL DEFAULT 0",
        "activated_at": "TEXT",
        "rebuild_status": "TEXT",
    }
    for column_name, column_sql in required_columns.items():
        if column_name not in existing_columns:
            connection.execute(f"ALTER TABLE index_state ADD COLUMN {column_name} {column_sql}")
