from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

from src.chat.models import ChatConversation, StoredChatMessage
from src.database import connect_database, initialize_database


class ChatRepositoryError(RuntimeError):
    pass


class ChatRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def initialize(self) -> None:
        initialize_database(self.database_path)

    def create_conversation(self, title: str) -> ChatConversation:
        self.initialize()
        conversation_id = uuid.uuid4().hex
        now = utc_now_iso()
        try:
            with connect_database(self.database_path) as connection:
                connection.execute(
                    """
                    INSERT INTO chat_conversations (id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (conversation_id, title, now, now),
                )
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise ChatRepositoryError("Unable to create chat conversation.") from exc
        return ChatConversation(conversation_id, title, now, now)

    def list_conversations(self) -> list[ChatConversation]:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                rows = connection.execute(
                    """
                    SELECT id, title, created_at, updated_at
                    FROM chat_conversations
                    ORDER BY updated_at DESC, id DESC
                    """
                ).fetchall()
        except sqlite3.DatabaseError as exc:
            raise ChatRepositoryError("Unable to list chat conversations.") from exc
        return [_conversation_from_row(row) for row in rows]

    def get_conversation(self, conversation_id: str) -> ChatConversation | None:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                row = connection.execute(
                    """
                    SELECT id, title, created_at, updated_at
                    FROM chat_conversations
                    WHERE id = ?
                    """,
                    (conversation_id,),
                ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise ChatRepositoryError("Unable to load chat conversation.") from exc
        return _conversation_from_row(row) if row else None

    def rename_conversation(self, conversation_id: str, title: str) -> ChatConversation:
        self.initialize()
        now = utc_now_iso()
        try:
            with connect_database(self.database_path) as connection:
                cursor = connection.execute(
                    """
                    UPDATE chat_conversations
                    SET title = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (title, now, conversation_id),
                )
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise ChatRepositoryError("Unable to rename chat conversation.") from exc
        if cursor.rowcount == 0:
            raise ChatRepositoryError("Chat conversation was not found.")
        loaded = self.get_conversation(conversation_id)
        if loaded is None:
            raise ChatRepositoryError("Chat conversation was not found.")
        return loaded

    def delete_conversation(self, conversation_id: str) -> None:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                connection.execute("DELETE FROM chat_messages WHERE conversation_id = ?", (conversation_id,))
                cursor = connection.execute("DELETE FROM chat_conversations WHERE id = ?", (conversation_id,))
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise ChatRepositoryError("Unable to delete chat conversation.") from exc
        if cursor.rowcount == 0:
            raise ChatRepositoryError("Chat conversation was not found.")

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        metadata: dict[str, object] | None = None,
    ) -> StoredChatMessage:
        self.initialize()
        message_id = uuid.uuid4().hex
        now = utc_now_iso()
        try:
            metadata_json = json.dumps(metadata or {}, ensure_ascii=False, sort_keys=True)
            with connect_database(self.database_path) as connection:
                conversation = connection.execute(
                    "SELECT id FROM chat_conversations WHERE id = ?",
                    (conversation_id,),
                ).fetchone()
                if conversation is None:
                    raise ChatRepositoryError("Chat conversation was not found.")
                row = connection.execute(
                    "SELECT COALESCE(MAX(sequence_number), 0) + 1 AS next_sequence FROM chat_messages WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchone()
                sequence_number = int(row["next_sequence"])
                connection.execute(
                    """
                    INSERT INTO chat_messages (id, conversation_id, role, content, sequence_number, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (message_id, conversation_id, role, content, sequence_number, metadata_json, now),
                )
                connection.execute(
                    "UPDATE chat_conversations SET updated_at = ? WHERE id = ?",
                    (now, conversation_id),
                )
                connection.commit()
        except ChatRepositoryError:
            raise
        except (TypeError, ValueError) as exc:
            raise ChatRepositoryError("Unable to serialize chat message metadata.") from exc
        except sqlite3.DatabaseError as exc:
            raise ChatRepositoryError("Unable to add chat message.") from exc
        return StoredChatMessage(message_id, conversation_id, role, content, sequence_number, metadata or {}, now)

    def list_messages(self, conversation_id: str) -> list[StoredChatMessage]:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                rows = connection.execute(
                    """
                    SELECT id, conversation_id, role, content, sequence_number, metadata_json, created_at
                    FROM chat_messages
                    WHERE conversation_id = ?
                    ORDER BY sequence_number ASC, id ASC
                    """,
                    (conversation_id,),
                ).fetchall()
        except sqlite3.DatabaseError as exc:
            raise ChatRepositoryError("Unable to list chat messages.") from exc
        return [_message_from_row(row) for row in rows]

    def clear_messages(self, conversation_id: str) -> None:
        self.initialize()
        now = utc_now_iso()
        try:
            with connect_database(self.database_path) as connection:
                conversation = connection.execute(
                    "SELECT id FROM chat_conversations WHERE id = ?",
                    (conversation_id,),
                ).fetchone()
                if conversation is None:
                    raise ChatRepositoryError("Chat conversation was not found.")
                connection.execute("DELETE FROM chat_messages WHERE conversation_id = ?", (conversation_id,))
                connection.execute(
                    "UPDATE chat_conversations SET updated_at = ? WHERE id = ?",
                    (now, conversation_id),
                )
                connection.commit()
        except ChatRepositoryError:
            raise
        except sqlite3.DatabaseError as exc:
            raise ChatRepositoryError("Unable to clear chat messages.") from exc


def _conversation_from_row(row: sqlite3.Row) -> ChatConversation:
    return ChatConversation(
        id=row["id"],
        title=row["title"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _message_from_row(row: sqlite3.Row) -> StoredChatMessage:
    metadata: dict[str, object] = {}
    malformed = False
    raw_metadata = row["metadata_json"]
    if raw_metadata:
        try:
            parsed = json.loads(raw_metadata)
            metadata = parsed if isinstance(parsed, dict) else {}
            malformed = not isinstance(parsed, dict)
        except json.JSONDecodeError:
            metadata = {}
            malformed = True
    return StoredChatMessage(
        id=row["id"],
        conversation_id=row["conversation_id"],
        role=row["role"],
        content=row["content"],
        sequence_number=int(row["sequence_number"]),
        metadata=metadata,
        created_at=row["created_at"],
        malformed_metadata=malformed,
    )


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()
