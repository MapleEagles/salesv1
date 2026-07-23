from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

from src.customers.communications.models import (
    CommunicationDraft,
    CommunicationDraftStatus,
    CommunicationGenerationMode,
    CommunicationLanguage,
    CommunicationTone,
)
from src.database import connect_database, initialize_database


class CommunicationDraftRepositoryError(RuntimeError):
    pass


class CommunicationDraftRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def initialize(self) -> None:
        initialize_database(self.database_path)

    def create(
        self,
        *,
        project_id: str,
        draft_type: str,
        title: str,
        subject: str,
        body: str,
        language: CommunicationLanguage,
        tone: CommunicationTone,
        status: CommunicationDraftStatus,
        generation_mode: CommunicationGenerationMode,
        source_metadata: dict[str, object] | None = None,
        context_metadata: dict[str, object] | None = None,
    ) -> CommunicationDraft:
        self.initialize()
        draft_id = uuid.uuid4().hex
        now = utc_now_iso()
        try:
            source_json = json.dumps(source_metadata or {}, ensure_ascii=False, sort_keys=True)
            context_json = json.dumps(context_metadata or {}, ensure_ascii=False, sort_keys=True)
            with connect_database(self.database_path) as connection:
                connection.execute(
                    """
                    INSERT INTO customer_communication_drafts (
                        id, project_id, draft_type, title, subject, body, language, tone, status,
                        generation_mode, source_metadata_json, context_metadata_json, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        draft_id,
                        project_id,
                        draft_type,
                        title,
                        subject,
                        body,
                        language.value,
                        tone.value,
                        status.value,
                        generation_mode.value,
                        source_json,
                        context_json,
                        now,
                        now,
                    ),
                )
                connection.commit()
        except (TypeError, ValueError) as exc:
            raise CommunicationDraftRepositoryError("Unable to serialize draft metadata.") from exc
        except sqlite3.IntegrityError as exc:
            raise CommunicationDraftRepositoryError("Unable to create communication draft for the selected project.") from exc
        except sqlite3.DatabaseError as exc:
            raise CommunicationDraftRepositoryError("Unable to create communication draft.") from exc
        loaded = self.get(draft_id)
        if loaded is None:
            raise CommunicationDraftRepositoryError("Unable to load created communication draft.")
        return loaded

    def get(self, draft_id: str) -> CommunicationDraft | None:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                row = connection.execute(
                    """
                    SELECT id, project_id, draft_type, title, subject, body, language, tone, status,
                           generation_mode, source_metadata_json, context_metadata_json, created_at, updated_at
                    FROM customer_communication_drafts
                    WHERE id = ?
                    """,
                    (draft_id,),
                ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise CommunicationDraftRepositoryError("Unable to load communication draft.") from exc
        return _draft_from_row(row) if row else None

    def list_by_project(self, project_id: str) -> list[CommunicationDraft]:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                rows = connection.execute(
                    """
                    SELECT id, project_id, draft_type, title, subject, body, language, tone, status,
                           generation_mode, source_metadata_json, context_metadata_json, created_at, updated_at
                    FROM customer_communication_drafts
                    WHERE project_id = ?
                    ORDER BY updated_at DESC, created_at DESC, id DESC
                    """,
                    (project_id,),
                ).fetchall()
        except sqlite3.DatabaseError as exc:
            raise CommunicationDraftRepositoryError("Unable to list communication drafts.") from exc
        return [_draft_from_row(row) for row in rows]

    def update(
        self,
        draft_id: str,
        *,
        title: str,
        subject: str,
        body: str,
        language: CommunicationLanguage,
        tone: CommunicationTone,
        status: CommunicationDraftStatus,
        generation_mode: CommunicationGenerationMode,
        source_metadata: dict[str, object],
        context_metadata: dict[str, object],
    ) -> CommunicationDraft:
        self.initialize()
        now = utc_now_iso()
        try:
            source_json = json.dumps(source_metadata, ensure_ascii=False, sort_keys=True)
            context_json = json.dumps(context_metadata, ensure_ascii=False, sort_keys=True)
            with connect_database(self.database_path) as connection:
                cursor = connection.execute(
                    """
                    UPDATE customer_communication_drafts
                    SET title = ?, subject = ?, body = ?, language = ?, tone = ?, status = ?,
                        generation_mode = ?, source_metadata_json = ?, context_metadata_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        title,
                        subject,
                        body,
                        language.value,
                        tone.value,
                        status.value,
                        generation_mode.value,
                        source_json,
                        context_json,
                        now,
                        draft_id,
                    ),
                )
                connection.commit()
        except (TypeError, ValueError) as exc:
            raise CommunicationDraftRepositoryError("Unable to serialize draft metadata.") from exc
        except sqlite3.DatabaseError as exc:
            raise CommunicationDraftRepositoryError("Unable to update communication draft.") from exc
        if cursor.rowcount == 0:
            raise CommunicationDraftRepositoryError("Communication draft was not found.")
        loaded = self.get(draft_id)
        if loaded is None:
            raise CommunicationDraftRepositoryError("Communication draft was not found.")
        return loaded

    def delete(self, draft_id: str) -> None:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                cursor = connection.execute("DELETE FROM customer_communication_drafts WHERE id = ?", (draft_id,))
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise CommunicationDraftRepositoryError("Unable to delete communication draft.") from exc
        if cursor.rowcount == 0:
            raise CommunicationDraftRepositoryError("Communication draft was not found.")


def _draft_from_row(row: sqlite3.Row) -> CommunicationDraft:
    return CommunicationDraft(
        id=row["id"],
        project_id=row["project_id"],
        draft_type=row["draft_type"],
        title=row["title"],
        subject=row["subject"],
        body=row["body"],
        language=CommunicationLanguage(row["language"]),
        tone=CommunicationTone(row["tone"]),
        status=CommunicationDraftStatus(row["status"]),
        generation_mode=CommunicationGenerationMode(row["generation_mode"]),
        source_metadata=_json_dict(row["source_metadata_json"]),
        context_metadata=_json_dict(row["context_metadata_json"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _json_dict(raw: str | None) -> dict[str, object]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"malformed_metadata": True}
    return parsed if isinstance(parsed, dict) else {"malformed_metadata": True}


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()
