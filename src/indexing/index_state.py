from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from src.database import connect_database, initialize_database


INDEX_STATE_ID = "vector_index"


@dataclass(frozen=True)
class IndexStalenessStatus:
    stale: bool
    reason: str | None = None
    changed_at: str | None = None
    last_indexed_at: str | None = None
    active_collection_name: str | None = None
    previous_collection_name: str | None = None
    active_generation: int = 0
    activated_at: str | None = None
    rebuild_status: str | None = None


class IndexStateService:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def get_index_status(self) -> IndexStalenessStatus:
        initialize_database(self.database_path)
        with connect_database(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT
                    stale, reason, changed_at, last_indexed_at,
                    active_collection_name, previous_collection_name,
                    active_generation, activated_at, rebuild_status
                FROM index_state
                WHERE id = ?
                """,
                (INDEX_STATE_ID,),
            ).fetchone()
        if row is None:
            return IndexStalenessStatus(stale=False)
        return IndexStalenessStatus(
            stale=bool(row["stale"]),
            reason=row["reason"],
            changed_at=row["changed_at"],
            last_indexed_at=row["last_indexed_at"],
            active_collection_name=row["active_collection_name"],
            previous_collection_name=row["previous_collection_name"],
            active_generation=int(row["active_generation"] or 0),
            activated_at=row["activated_at"],
            rebuild_status=row["rebuild_status"],
        )

    def is_index_stale(self) -> bool:
        return self.get_index_status().stale

    def mark_index_stale(self, reason: str) -> IndexStalenessStatus:
        cleaned_reason = sanitize_stale_reason(reason)
        now = utc_now_iso()
        initialize_database(self.database_path)
        try:
            with connect_database(self.database_path) as connection:
                current = connection.execute(
                    "SELECT last_indexed_at FROM index_state WHERE id = ?",
                    (INDEX_STATE_ID,),
                ).fetchone()
                last_indexed_at = current["last_indexed_at"] if current else None
                connection.execute(
                    """
                    INSERT INTO index_state (id, stale, reason, changed_at, last_indexed_at)
                    VALUES (?, 1, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        stale = 1,
                        reason = excluded.reason,
                        changed_at = excluded.changed_at
                    """,
                    (INDEX_STATE_ID, cleaned_reason, now, last_indexed_at),
                )
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise RuntimeError("Unable to mark vector index stale.") from exc
        return self.get_index_status()

    def mark_index_fresh(self) -> IndexStalenessStatus:
        now = utc_now_iso()
        initialize_database(self.database_path)
        try:
            with connect_database(self.database_path) as connection:
                connection.execute(
                    """
                    INSERT INTO index_state (id, stale, reason, changed_at, last_indexed_at)
                    VALUES (?, 0, NULL, NULL, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        stale = 0,
                        reason = NULL,
                        changed_at = NULL,
                        last_indexed_at = excluded.last_indexed_at
                    """,
                    (INDEX_STATE_ID, now),
                )
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise RuntimeError("Unable to mark vector index fresh.") from exc
        return self.get_index_status()


def sanitize_stale_reason(reason: str) -> str:
    cleaned = reason.strip()
    if not cleaned:
        return "document_library_changed"
    return cleaned[:80]


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()
