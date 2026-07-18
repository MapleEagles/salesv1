from __future__ import annotations

import sqlite3
from pathlib import Path


DATABASE_FILE_NAME = "adhesive_engineer.db"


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


def get_database_path(database_dir: Path) -> Path:
    return database_dir / DATABASE_FILE_NAME


def connect_database(database_path: Path) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(database_path: Path) -> None:
    with connect_database(database_path) as connection:
        connection.execute(DOCUMENTS_SCHEMA)
        connection.execute(DOCUMENT_SECTIONS_SCHEMA)
        connection.execute(KNOWLEDGE_CHUNKS_SCHEMA)
        connection.commit()
