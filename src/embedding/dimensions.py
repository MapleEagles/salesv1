from __future__ import annotations

import sqlite3
from pathlib import Path

from src.database import connect_database


def latest_embedding_dimension(database_path: Path, provider: str, model_name: str) -> int:
    try:
        with connect_database(database_path) as connection:
            row = connection.execute(
                """
                SELECT embedding_dimension
                FROM chunk_embeddings
                WHERE provider = ? AND model_name = ?
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (provider, model_name),
            ).fetchone()
    except sqlite3.Error:
        return 0
    if row is None:
        return 0
    return int(row["embedding_dimension"] or 0)
