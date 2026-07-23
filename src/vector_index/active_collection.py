from __future__ import annotations

import re
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable

from src.database import connect_database, initialize_database
from src.indexing.index_state import INDEX_STATE_ID


MANAGED_COLLECTION_PREFIX = "adhesive_documents_v_"


@dataclass(frozen=True)
class ActiveCollectionState:
    active_collection_name: str | None
    previous_collection_name: str | None
    active_generation: int
    activated_at: str | None
    rebuild_status: str | None


class ActiveCollectionProvider:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def get_state(self) -> ActiveCollectionState:
        initialize_database(self.database_path)
        with connect_database(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT active_collection_name, previous_collection_name,
                       active_generation, activated_at, rebuild_status
                FROM index_state
                WHERE id = ?
                """,
                (INDEX_STATE_ID,),
            ).fetchone()
        if row is None:
            return ActiveCollectionState(None, None, 0, None, None)
        return ActiveCollectionState(
            active_collection_name=row["active_collection_name"],
            previous_collection_name=row["previous_collection_name"],
            active_generation=int(row["active_generation"] or 0),
            activated_at=row["activated_at"],
            rebuild_status=row["rebuild_status"],
        )

    def get_active_collection_name(self) -> str | None:
        return self.get_state().active_collection_name

    def initialize_legacy_active_collection(
        self,
        legacy_collection_name: str,
        collection_exists: Callable[[str], bool],
    ) -> ActiveCollectionState:
        state = self.get_state()
        if state.active_collection_name:
            return state
        active_name = legacy_collection_name if collection_exists(legacy_collection_name) else None
        initialize_database(self.database_path)
        with connect_database(self.database_path) as connection:
            current = connection.execute(
                "SELECT stale, reason, changed_at, last_indexed_at FROM index_state WHERE id = ?",
                (INDEX_STATE_ID,),
            ).fetchone()
            stale = int(current["stale"]) if current else 0
            reason = current["reason"] if current else None
            changed_at = current["changed_at"] if current else None
            last_indexed_at = current["last_indexed_at"] if current else None
            connection.execute(
                """
                INSERT INTO index_state (
                    id, stale, reason, changed_at, last_indexed_at,
                    active_collection_name, previous_collection_name,
                    active_generation, activated_at, rebuild_status
                )
                VALUES (?, ?, ?, ?, ?, ?, NULL, 0, NULL, ?)
                ON CONFLICT(id) DO UPDATE SET
                    active_collection_name = COALESCE(index_state.active_collection_name, excluded.active_collection_name),
                    rebuild_status = excluded.rebuild_status
                """,
                (INDEX_STATE_ID, stale, reason, changed_at, last_indexed_at, active_name, "legacy_initialized" if active_name else "empty_initialized"),
            )
            connection.commit()
        return self.get_state()

    def allocate_staging_collection_name(self) -> str:
        timestamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S%f")
        return normalize_managed_collection_name(f"{MANAGED_COLLECTION_PREFIX}{timestamp}_{secrets.token_hex(4)}")

    def activate_collection(self, collection_name: str, status: str = "active") -> ActiveCollectionState:
        cleaned_name = normalize_managed_collection_name(collection_name)
        now = datetime.now(UTC).isoformat()
        initialize_database(self.database_path)
        try:
            with connect_database(self.database_path) as connection:
                current = connection.execute(
                    """
                    SELECT active_collection_name, active_generation
                    FROM index_state
                    WHERE id = ?
                    """,
                    (INDEX_STATE_ID,),
                ).fetchone()
                previous_name = current["active_collection_name"] if current else None
                generation = int(current["active_generation"] or 0) + 1 if current else 1
                connection.execute("BEGIN")
                connection.execute(
                    """
                    INSERT INTO index_state (
                        id, stale, reason, changed_at, last_indexed_at,
                        active_collection_name, previous_collection_name,
                        active_generation, activated_at, rebuild_status
                    )
                    VALUES (?, 0, NULL, NULL, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        stale = 0,
                        reason = NULL,
                        changed_at = NULL,
                        last_indexed_at = excluded.last_indexed_at,
                        active_collection_name = excluded.active_collection_name,
                        previous_collection_name = excluded.previous_collection_name,
                        active_generation = excluded.active_generation,
                        activated_at = excluded.activated_at,
                        rebuild_status = excluded.rebuild_status
                    """,
                    (INDEX_STATE_ID, now, cleaned_name, previous_name, generation, now, status),
                )
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise RuntimeError("Unable to activate vector collection.") from exc
        return self.get_state()

    def protected_collection_names(self) -> set[str]:
        state = self.get_state()
        return {name for name in (state.active_collection_name, state.previous_collection_name) if name}


def normalize_managed_collection_name(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_-.")
    normalized = re.sub(r"_+", "_", normalized)
    if not normalized:
        raise ValueError("Collection name must not be blank.")
    if len(normalized) < 3:
        normalized = f"{normalized}_idx"
    return normalized[:512]


def is_managed_collection_name(value: str) -> bool:
    return value.startswith(MANAGED_COLLECTION_PREFIX)
